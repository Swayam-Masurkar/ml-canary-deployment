
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.data.data_loader import load_dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = PROJECT_ROOT / "logs"

SIMULATION_FILE = LOG_DIR / "simulation_results.csv"
OUTPUT_FILE = LOG_DIR / "drift_metrics.csv"

EPSILON = 1e-10
NUMBER_OF_BINS = 10


class DriftDetector:

    def __init__(self):
        self.reference_data = None
        self.bin_edges = {}

    def load_reference_data(self):
        """Load training data to establish reference distributions."""

        df = load_dataset()

        train_df, _ = train_test_split(
            df,
            test_size=0.2,
            random_state=42,
            stratify=df["Class"]
        )

        self.reference_data = train_df.drop(
            columns=["Class"]
        )

        print("Reference data loaded:", self.reference_data.shape)

    
    def create_reference_bins(self):
        """Create quantile-based reference bins."""

        for feature in self.reference_data.columns:

            values = self.reference_data[feature].values

            # Calculate quantile-based bin edges.
            quantiles = np.linspace(
                0,
                1,
                NUMBER_OF_BINS + 1
            )

            edges = np.quantile(values, quantiles)

            # Remove duplicate edges.
            edges = np.unique(edges)

            # Ensure at least two valid edges.
            if len(edges) < 2:
                minimum = np.min(values)
                maximum = np.max(values)

                edges = np.array([
                    minimum - EPSILON,
                    maximum + EPSILON
                ])

            # Extend outer bins to include future values.
            edges[0] = -np.inf
            edges[-1] = np.inf

            self.bin_edges[feature] = edges

        print("Quantile-based reference bins created for all features.")


    def calculate_kl_divergence(self, reference, current, edges):
        """Calculate KL divergence between two distributions."""

        reference_counts, _ = np.histogram(
            reference,
            bins=edges
        )

        current_counts, _ = np.histogram(
            current,
            bins=edges
        )

        # Convert counts into probability distributions.
        p = reference_counts.astype(float) + EPSILON
        q = current_counts.astype(float) + EPSILON

        p = p / p.sum()
        q = q / q.sum()

        # KL divergence: D_KL(P || Q)
        kl_divergence = np.sum(
            p * np.log(p / q)
        )

        return float(kl_divergence)

    def detect_batch_drift(self, batch):

        feature_scores = {}

        for feature in self.reference_data.columns:

            reference = self.reference_data[feature].values
            current = batch[feature].values

            score = self.calculate_kl_divergence(
                reference,
                current,
                self.bin_edges[feature]
            )

            feature_scores[feature] = score

        overall_score = np.mean(
            list(feature_scores.values())
        )

        return feature_scores, float(overall_score)

    
    def run_detection(self):

        if not SIMULATION_FILE.exists():
            raise FileNotFoundError(
                f"Simulation file not found: {SIMULATION_FILE}"
            )

        results = pd.read_csv(SIMULATION_FILE)

        feature_columns = list(self.reference_data.columns)

        if "transaction_index" not in results.columns:
            raise ValueError(
                "transaction_index column is missing from simulation results."
            )

        # Load original dataset only once.
        original_data = load_dataset()

        # Validate transaction indices.
        indices = results["transaction_index"].astype(int)

        if not indices.between(0, len(original_data) - 1).all():
            raise ValueError("Invalid transaction indices found.")

        all_scores = []
        batch_size = 500

        for batch_number, start in enumerate(
            range(0, len(results), batch_size), start=1
        ):

            batch_results = results.iloc[start:start + batch_size]

            # Retrieve original transaction features.
            batch_indices = batch_results[
                "transaction_index"
            ].astype(int)

            batch_features = original_data.loc[
                batch_indices,
                feature_columns
            ]

            feature_scores, overall_score = self.detect_batch_drift(
                batch_features
            )

            all_scores.append({
                "batch_number": batch_number,
                "transactions": len(batch_features),
                "overall_drift_score": overall_score,
                "max_feature_drift": max(feature_scores.values())
            })

            print(
                f"Batch {batch_number}: "
                f"Drift Score = {overall_score:.6f}"
            )

        drift_df = pd.DataFrame(all_scores)

        drift_df.to_csv(OUTPUT_FILE, index=False)

        print("\n========== DRIFT DETECTION SUMMARY ==========")
        print(drift_df.to_string(index=False))

        print("\nDrift results saved to:")
        print(OUTPUT_FILE)



if __name__ == "__main__":

    detector = DriftDetector()

    detector.load_reference_data()
    detector.create_reference_bins()
    detector.run_detection()
