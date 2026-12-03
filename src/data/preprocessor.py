
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_data(df):

    # Separate features and target
    X = df.drop("Class", axis=1)
    y = df["Class"]

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Scale numerical features
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Convert scaled arrays back to DataFrames
    X_train_scaled = pd.DataFrame(
        X_train_scaled,
        columns=X.columns,
        index=X_train.index
    )

    X_test_scaled = pd.DataFrame(
        X_test_scaled,
        columns=X.columns,
        index=X_test.index
    )

    print("\n--- Preprocessing Results ---")
    print("Training samples:", len(X_train_scaled))
    print("Testing samples:", len(X_test_scaled))

    print("\nTraining fraud distribution:")
    print(y_train.value_counts())

    print("\nTesting fraud distribution:")
    print(y_test.value_counts())

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        scaler
    )
