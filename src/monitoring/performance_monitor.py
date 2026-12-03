
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = PROJECT_ROOT / "logs"

INPUT_FILE = LOG_DIR / "simulation_results.csv"
OUTPUT_FILE = LOG_DIR / "performance_metrics.csv"


class PerformanceMonitor:

    def calculate_metrics(self, results):

        metrics = []

        for model_name, model_data in results.groupby(
            "assigned_model"
        ):

            y_true = model_data["actual_class"]
            y_pred = model_data["prediction"]
            y_prob = model_data["fraud_probability"]

            tn, fp, fn, tp = confusion_matrix(
                y_true,
                y_pred,
                labels=[0, 1]
            ).ravel()

            precision = precision_score(
                y_true, y_pred, zero_division=0
            )

            recall = recall_score(
                y_true, y_pred, zero_division=0
            )

            f1 = f1_score(
                y_true, y_pred, zero_division=0
            )

            fpr = fp / (fp + tn) if (fp + tn) else 0

            # PR-AUC requires at least one positive example
            pr_auc = (
                average_precision_score(y_true, y_prob)
                if (y_true == 1).any()
                else None
            )

            metrics.append({
                "model": model_name,
                "transactions": len(model_data),
                "true_positives": tp,
                "false_positives": fp,
                "true_negatives": tn,
                "false_negatives": fn,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "false_positive_rate": fpr,
                "pr_auc": pr_auc
            })

        return pd.DataFrame(metrics)

    def run_monitoring(self):

        if not INPUT_FILE.exists():
            raise FileNotFoundError(
                f"Simulation results not found: {INPUT_FILE}"
            )

        results = pd.read_csv(INPUT_FILE)

        required_columns = [
            "assigned_model",
            "prediction",
            "fraud_probability",
            "actual_class"
        ]

        if not all(col in results.columns for col in required_columns):
            raise ValueError("Simulation results are missing required columns.")

        metrics = self.calculate_metrics(results)

        metrics.to_csv(OUTPUT_FILE, index=False)

        print("\n========== PERFORMANCE MONITORING ==========")
        print(metrics.to_string(index=False))

        print("\nPerformance metrics saved to:")
        print(OUTPUT_FILE)


if __name__ == "__main__":

    monitor = PerformanceMonitor()
    monitor.run_monitoring()
