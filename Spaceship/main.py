import os
import pandas as pd
from src.data_processing import load_data, handle_missing_values
from src.feature_engineering import extract_features, encode_categoricals
from src.models import train_and_postprocess
from src.utils import save_submission

def main():
    train_path = "data/train.csv"
    test_path = "data/test.csv"

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError("Please place train.csv and test.csv in the data/ folder.")

    print("1/4 Loading dataset...")
    train_df, test_df = load_data(train_path, test_path)
    raw_test = test_df.copy()

    print("2/4 Relational Cleaning & Feature Engineering...")
    train_df = handle_missing_values(train_df)
    test_df = handle_missing_values(test_df)

    y = train_df["Transported"].astype(int)
    X = train_df.drop(columns=["Transported"])
    X_test = test_df.copy()

    X = extract_features(X)
    X_test = extract_features(X_test)

    X, X_test, cat_cols = encode_categoricals(X, X_test)

    print("3/4 Training & Group Post-Processing...")
    final_test_preds, cv_accuracy = train_and_postprocess(X, y, X_test, cat_cols)

    print("4/4 Generating submission file...")
    save_submission(raw_test, final_test_preds, "output/submission.csv")

if __name__ == "__main__":
    main()