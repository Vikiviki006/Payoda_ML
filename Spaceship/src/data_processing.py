import pandas as pd
import numpy as np

def load_data(train_path: str, test_path: str):
    """Load train and test datasets."""
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Advanced relational & domain-specific missing value imputation.
    """
    df = df.copy()

    # Extract GroupID and Surname
    df["GroupID"] = df["PassengerId"].str.split("_").str[0]
    df["Surname"] = df["Name"].str.split().str[-1]

    # Rule 1: Group Members share HomePlanet
    group_hp = df.groupby("GroupID")["HomePlanet"].first()
    df["HomePlanet"] = df["HomePlanet"].fillna(df["GroupID"].map(group_hp))

    # Rule 2: Group Members share Surname
    group_sn = df.groupby("GroupID")["Surname"].first()
    df["Surname"] = df["Surname"].fillna(df["GroupID"].map(group_sn))

    # Rule 3: Group Members often share Cabin
    group_cb = df.groupby("GroupID")["Cabin"].first()
    df["Cabin"] = df["Cabin"].fillna(df["GroupID"].map(group_cb))

    # Rule 4: Domain logic - Children (< 13) have zero spending
    spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    df["Age"] = df["Age"].fillna(df["Age"].median())
    for col in spend_cols:
        df.loc[(df["Age"] < 13) & (df[col].isnull()), col] = 0.0

    # Rule 5: CryoSleep spending consistency
    for col in spend_cols:
        df.loc[(df["CryoSleep"] == True) & (df[col].isnull()), col] = 0.0
        df[col] = df[col].fillna(df[col].median())

    total_spend = df[spend_cols].sum(axis=1)
    df.loc[(total_spend > 0) & (df["CryoSleep"].isnull()), "CryoSleep"] = False
    df["CryoSleep"] = df["CryoSleep"].fillna(df["CryoSleep"].mode()[0]).astype(bool)

    # Fill remaining categoricals
    df["HomePlanet"] = df["HomePlanet"].fillna(df["HomePlanet"].mode()[0])
    df["Destination"] = df["Destination"].fillna(df["Destination"].mode()[0])
    df["VIP"] = df["VIP"].fillna(False)

    return df