import joblib
import pandas as pd
import numpy as np
from src.data_processing import handle_missing_values
from src.feature_engineering import extract_features, encode_categoricals

def predict_single_passenger(passenger_data: dict):
    """
    Takes a single passenger data dictionary, processes it through the feature pipeline,
    and returns whether they were Transported (True/False) with confidence scores.
    """
    # Convert input dict to DataFrame
    df = pd.DataFrame([passenger_data])
    
    # Process through pipeline
    df_cleaned = handle_missing_values(df)
    df_features = extract_features(df_cleaned)

    # Load metadata artifacts
    feature_cols = joblib.load("models/feature_columns.pkl")
    encoded_cols = joblib.load("models/encoded_columns.pkl")
    cat_cols = joblib.load("models/cat_cols.pkl")

    # Format categoricals
    for col in cat_cols:
        df_features[col] = df_features[col].fillna("Unknown").astype(str)

    # Align features with training columns
    drop_from_train = ["PassengerId", "GroupID", "Surname"]
    X_input = df_features.drop(columns=[col for col in drop_from_train if col in df_features.columns])
    
    # Reindex missing columns with 0/defaults
    X_input = X_input.reindex(columns=feature_cols, fill_value=0)

    # LGBM set
    X_lgb = X_input.copy()
    for col in cat_cols:
        X_lgb[col] = X_lgb[col].astype("category")

    # XGB set
    X_enc = pd.get_dummies(X_input, columns=cat_cols, drop_first=True)
    X_enc = X_enc.reindex(columns=encoded_cols, fill_value=0)

    # Load saved models
    cb_models = joblib.load("models/catboost_models.pkl")
    lgb_models = joblib.load("models/lightgbm_models.pkl")
    xgb_models = joblib.load("models/xgboost_models.pkl")

    # Predict across ensemble models
    n_models = len(cb_models)
    cb_prob = sum(model.predict_proba(X_input)[:, 1][0] for model in cb_models) / n_models
    lgb_prob = sum(model.predict_proba(X_lgb)[:, 1][0] for model in lgb_models) / n_models
    xgb_prob = sum(model.predict_proba(X_enc)[:, 1][0] for model in xgb_models) / n_models

    # Final Ensemble Weighting
    final_prob = (cb_prob * 0.50) + (lgb_prob * 0.30) + (xgb_prob * 0.20)
    is_transported = final_prob > 0.5

    print("\n==========================================")
    print("           MANUAL PREDICTION RESULT        ")
    print("==========================================")
    print(f"Passenger ID    : {passenger_data.get('PassengerId')}")
    print(f"Transported     : {is_transported}")
    print(f"Confidence      : {final_prob * 100:.2f}% Probability")
    print("==========================================\n")

if __name__ == "__main__":
    # Sample manual test record (You can modify these values to test custom data)
    sample_passenger = {
        "PassengerId": "9999_01",
        "HomePlanet": "Europa",
        "CryoSleep": True,
        "Cabin": "B/0/P",
        "Destination": "55 Cancri e",
        "Age": 28.0,
        "VIP": False,
        "RoomService": 0.0,
        "FoodCourt": 0.0,
        "ShoppingMall": 0.0,
        "Spa": 0.0,
        "VRDeck": 0.0,
        "Name": "John Doe"
    }

    predict_single_passenger(sample_passenger)