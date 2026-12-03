
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split

from src.data.data_loader import load_dataset
from src.models.model_predictor import ModelPredictor
from src.routing.traffic_router import TrafficRouter


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = PROJECT_ROOT / "logs"

LOG_DIR.mkdir(parents=True, exist_ok=True)


class BatchSimulator:

    def __init__(self, batch_size=500, max_batches=5):

        self.batch_size = batch_size
        self.max_batches = max_batches

        self.router = TrafficRouter(
            canary_percentage=10,
            random_state=42
        )

        self.predictor = ModelPredictor()

    def get_test_data(self):

        # Load the original dataset
        df = load_dataset()

        # Reproduce the same stratified 80/20 split
        _, test_df = train_test_split(
            df,
            test_size=0.2,
            random_state=42,
            stratify=df["Class"]
        )

        # Shuffle the held-out transactions
        test_df = test_df.sample(
            frac=1,
            random_state=42
        )

        return test_df

    def run_simulation(self):

        test_data = self.get_test_data()

        total_batches = (
            len(test_data) + self.batch_size - 1
        ) // self.batch_size

        batches_to_run = min(
            total_batches,
            self.max_batches
        )

        print("\n========== BATCH SIMULATION ==========")
        print("Total available test transactions:", len(test_data))
        print("Batch size:", self.batch_size)
        print("Batches to process:", batches_to_run)

        all_results = []

        for batch_number in range(batches_to_run):

            start = batch_number * self.batch_size
            end = start + self.batch_size

            batch = test_data.iloc[start:end]

            # Generate predictions using the actual ML models
            results = self.predictor.predict_batch(
                batch,
                self.router
            )

            all_results.append(results)

            model_a_count = (
                results["assigned_model"] == "Model A"
            ).sum()

            model_b_count = (
                results["assigned_model"] == "Model B"
            ).sum()

            fraud_count = (
                results["prediction"] == 1
            ).sum()

            print(f"\nBatch {batch_number + 1}")
            print("Transactions:", len(batch))
            print("Model A:", model_a_count)
            print("Model B:", model_b_count)
            print("Predicted fraud:", fraud_count)

        # Combine all batch results
        final_results = pd.concat(
            all_results,
            ignore_index=True
        )

        # Save results
        output_path = LOG_DIR / "simulation_results.csv"

        final_results.to_csv(
            output_path,
            index=False
        )

        print("\n========== SIMULATION SUMMARY ==========")
        print("Total processed:", len(final_results))

        print("\nTraffic distribution:")
        print(final_results["assigned_model"].value_counts())

        print("\nPrediction distribution:")
        print(final_results["prediction"].value_counts())

        print("\nResults saved to:")
        print(output_path)


if __name__ == "__main__":

    simulator = BatchSimulator(
        batch_size=500,
        max_batches=200
    )

    simulator.run_simulation()
