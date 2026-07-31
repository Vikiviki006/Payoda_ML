import pandas as pd
import numpy as np

def save_submission(test_df: pd.DataFrame, test_preds: np.ndarray, output_path: str = "output/submission.csv"):
    """Generates and saves final Kaggle submission format."""
    sub = pd.DataFrame({
        "PassengerId": test_df["PassengerId"],
        "Transported": test_preds > 0.5
    })
    sub.to_csv(output_path, index=False)
    print(f"Submission successfully saved to {output_path}")