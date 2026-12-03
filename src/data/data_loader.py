
import pandas as pd
from pathlib import Path


# Locate the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset path
DATASET_PATH = PROJECT_ROOT / "dataset" / "creditcard.csv"


def load_dataset():
    """Load the credit card fraud dataset."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    return df


def inspect_dataset(df):
    """Display basic information about the dataset."""

    print("\n--- Dataset Shape ---")
    print(df.shape)

    print("\n--- First 5 Rows ---")
    print(df.head())

    print("\n--- Missing Values ---")
    print(df.isnull().sum().sum())

    print("\n--- Class Distribution ---")
    print(df["Class"].value_counts())

    print("\n--- Fraud Percentage ---")
    print(df["Class"].value_counts(normalize=True) * 100)


if __name__ == "__main__":
    data = load_dataset()
    inspect_dataset(data)
