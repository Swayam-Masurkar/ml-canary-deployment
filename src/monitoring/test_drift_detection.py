
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.data.data_loader import load_dataset
from src.monitoring.drift_detector import DriftDetector

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_DIR = PROJECT_ROOT / "logs"

OUTPUT_FILE = LOG_DIR / "drift_test_results.csv"


def main():

    print("\n========== DRIFT DETECTION EXPERIMENT ==========")

    # 1. Load reference and test data.
    df = load_dataset()

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["Class"]
    )

    reference_data = train_df.drop(columns=["Class"])

    test_data = test_df.drop(columns=["Class"]).reset_index(drop=True)

    # 2. Initialize and prepare the detector.
    detector = DriftDetector()

    detector.load_reference_data()
    detector.create_reference_bins()

    # 3. Select one batch of normal transactions.
    normal_batch = test_data.iloc[:500].copy()

    # 4. Create an artificially shifted batch.
    drift_batch = normal_batch.copy()

    # Increase Amount and shift V1 to simulate changing patterns.
    drift_batch["Amount"] = drift_batch["Amount"] * 5
    drift_batch["V1"] = drift_batch["V1"] + 5

    # 5. Calculate drift scores.
    

    normal_features, normal_score = detector.detect_batch_drift(
        normal_batch
    )

    drift_features, drift_score = detector.detect_batch_drift(
        drift_batch
    )

    # 6. Display results.
    print("\n========== EXPERIMENT RESULTS ==========")

    print(f"Normal batch drift score: {normal_score:.6f}")
    print(f"Shifted batch drift score: {drift_score:.6f}")

    print("\nFeature-wise comparison:")

    comparison = pd.DataFrame({
        "feature": list(normal_features.keys()),
        "normal_drift": list(normal_features.values()),
        "shifted_drift": list(drift_features.values())
    })

    comparison["increase"] = (
        comparison["shifted_drift"] -
        comparison["normal_drift"]
    )

    comparison = comparison.sort_values(
        "increase",
        ascending=False
    )

    print("\nModified feature comparison:")

    print(
        comparison[
            comparison["feature"].isin(["V1", "Amount"])
        ].to_string(index=False)
    )

    print("\nTop 10 features:")

    print(comparison.head(10).to_string(index=False))

    # 7. Save experiment results.
    summary = pd.DataFrame([
        {
            "scenario": "Normal",
            "overall_drift_score": normal_score
        },
        {
            "scenario": "Artificially Shifted",
            "overall_drift_score": drift_score
        }
    ])

    summary.to_csv(OUTPUT_FILE, index=False)

    print("\nExperiment results saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
