
import joblib
import pandas as pd

from pathlib import Path

from src.routing.traffic_router import TrafficRouter


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"


class ModelPredictor:

    def __init__(self):

        # Load trained models
        self.model_a = joblib.load(
            MODEL_DIR / "model_a_logistic.joblib"
        )

        self.model_b = joblib.load(
            MODEL_DIR / "model_b_random_forest.joblib"
        )

        # Load saved scaler
        self.scaler = joblib.load(
            MODEL_DIR / "scaler.joblib"
        )

        print("Models and scaler loaded successfully!")

    def predict_batch(self, batch, router):

        if batch.empty:
            raise ValueError("Input batch cannot be empty.")

        # Preserve actual labels separately for later evaluation
        actual_labels = (
            batch["Class"].copy()
            if "Class" in batch.columns
            else None
        )

        # Remove target column before prediction
        X = batch.drop(columns=["Class"], errors="ignore")

        # Ensure the expected features are present
        expected_features = list(self.scaler.feature_names_in_)

        if list(X.columns) != expected_features:
            raise ValueError(
                "Input features do not match the training features."
            )

        # Scale incoming transactions
        X_scaled = pd.DataFrame(
            self.scaler.transform(X),
            columns=expected_features,
            index=X.index
        )

        # Get routing assignments
        assignments = router.route_batch(len(X))

        predictions = [None] * len(X)
        probabilities = [None] * len(X)

        # Find transactions assigned to each model
        model_a_indices = [
            i for i, model in enumerate(assignments)
            if model == "A"
        ]

        model_b_indices = [
            i for i, model in enumerate(assignments)
            if model == "B"
        ]

        # Execute Model A predictions
        if model_a_indices:

            model_a_data = X_scaled.iloc[model_a_indices]

            predictions_a = self.model_a.predict(model_a_data)

            probabilities_a = self.model_a.predict_proba(
                model_a_data
            )[:, 1]

            for position, prediction, probability in zip(
                model_a_indices,
                predictions_a,
                probabilities_a
            ):
                predictions[position] = int(prediction)
                probabilities[position] = float(probability)

        # Execute Model B predictions
        if model_b_indices:

            model_b_data = X_scaled.iloc[model_b_indices]

            predictions_b = self.model_b.predict(model_b_data)

            probabilities_b = self.model_b.predict_proba(
                model_b_data
            )[:, 1]

            for position, prediction, probability in zip(
                model_b_indices,
                predictions_b,
                probabilities_b
            ):
                predictions[position] = int(prediction)
                probabilities[position] = float(probability)

        # Prepare prediction results
        results = pd.DataFrame({
            "transaction_index": batch.index,
            "assigned_model": [
                "Model A" if model == "A" else "Model B"
                for model in assignments
            ],
            "prediction": predictions,
            "fraud_probability": probabilities
        })

        # Attach actual labels only for later evaluation
        if actual_labels is not None:
            results["actual_class"] = actual_labels.to_numpy()

        return results


if __name__ == "__main__":

    from src.data.data_loader import load_dataset

    # Load a sample of 100 transactions
    df = load_dataset()

    batch = df.sample(n=100, random_state=42)

    # Initialize router and predictor
    router = TrafficRouter(canary_percentage=10)

    predictor = ModelPredictor()

    # Generate predictions
    results = predictor.predict_batch(batch, router)

    print("\n--- Prediction Results ---")
    print(results.head(10).to_string(index=False))

    print("\n--- Traffic Distribution ---")
    print(results["assigned_model"].value_counts())

    print("\n--- Prediction Distribution ---")
    print(results["prediction"].value_counts())

    print("\n--- Average Fraud Probability ---")
    print(results["fraud_probability"].mean())
