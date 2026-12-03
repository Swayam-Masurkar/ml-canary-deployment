
from src.data.data_loader import load_dataset
from src.data.preprocessor import preprocess_data


df = load_dataset()

X_train, X_test, y_train, y_test, scaler = preprocess_data(df)

print("\nPreprocessing completed successfully!")
