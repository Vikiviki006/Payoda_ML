import pandas as pd
import numpy as np

def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Generates cabin, expenditure, demographic, and group aggregation features."""
    df = df.copy()

    spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    
    # Expenditure Breakdown
    df["TotalSpend"] = df[spend_cols].sum(axis=1)
    df["NoSpend"] = (df["TotalSpend"] == 0).astype(int)
    
    # Amenities breakdown ratios
    for col in spend_cols:
        df[f"{col}_Ratio"] = np.where(df["TotalSpend"] > 0, df[col] / (df["TotalSpend"] + 1), 0)

    # Cabin Parsing
    df[["Deck", "CabinNum", "Side"]] = df["Cabin"].str.split("/", expand=True)
    df["CabinNum"] = pd.to_numeric(df["CabinNum"], errors="coerce").fillna(-1)

    # Group Features
    df["GroupSize"] = df.groupby("GroupID")["GroupID"].transform("count")
    df["IsAlone"] = (df["GroupSize"] == 1).astype(int)

    # Family Size
    df["Surname"] = df["Name"].str.split().str[-1]
    df["FamilySize"] = df.groupby("Surname")["Surname"].transform("count").fillna(1)

    # Age Grouping
    df["IsChild"] = (df["Age"] < 13).astype(int)

    # Drop identifiers unnecessary for model training
    drop_cols = ["Name", "Cabin"]
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])

    return df

def encode_categoricals(train_df: pd.DataFrame, test_df: pd.DataFrame):
    """Safely converts object/bool columns to string for tree algorithms."""
    cat_cols = train_df.select_dtypes(include=['object', 'bool', 'category']).columns.tolist()
    
    # Exclude IDs used for post-processing
    exclude = ["PassengerId", "GroupID", "Surname"]
    cat_cols = [c for c in cat_cols if c not in exclude]

    for col in cat_cols:
        train_df[col] = train_df[col].fillna("Unknown").astype(str)
        test_df[col] = test_df[col].fillna("Unknown").astype(str)
        
    return train_df, test_df, cat_cols