
import joblib

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)

from src.data.data_loader import load_dataset
from src.data.preprocessor import preprocess_data


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


def evaluate_model(name, model, X_test, y_test):

    # Predictions
    predictions = model.predict(X_test)

    # Fraud probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    # Evaluation metrics
    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    pr_auc = average_precision_score(
        y_test, probabilities
    )

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    print(f"\n========== {name} ==========")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")
    print(f"False Positive Rate: {fpr:.4f}")

    print("\nConfusion Matrix:")
    print(f"True Negatives:  {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives:  {tp}")


def train_models():

    # Load and preprocess dataset
    df = load_dataset()

    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)

    # Model A: Logistic Regression
    model_a = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    print("\nTraining Model A: Logistic Regression...")
    model_a.fit(X_train, y_train)

    # Model B: Random Forest
    model_b = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining Model B: Random Forest...")
    model_b.fit(X_train, y_train)

    # Evaluate both models
    evaluate_model("Model A - Logistic Regression",
                   model_a, X_test, y_test)

    evaluate_model("Model B - Random Forest",
                   model_b, X_test, y_test)

    # Save models and scaler
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")
    joblib.dump(model_a, MODEL_DIR / "model_a_logistic.joblib")
    joblib.dump(model_b, MODEL_DIR / "model_b_random_forest.joblib")

    print("\nModels and scaler saved successfully!")


if __name__ == "__main__":
    train_models()
