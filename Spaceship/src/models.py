import os
import joblib
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score

def train_and_postprocess(X_full, y_full, X_test_full, cat_cols, n_splits=10, random_state=42):
    """
    Trains CatBoost + LightGBM + XGBoost, saves model artifacts to models/,
    and applies Group-Matching Post-Processing.
    """
    drop_from_train = ["PassengerId", "GroupID", "Surname"]
    X = X_full.drop(columns=drop_from_train)
    X_test = X_test_full.drop(columns=drop_from_train)

    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    X_lgb, X_test_lgb = X.copy(), X_test.copy()
    for col in cat_cols:
        X_lgb[col] = X_lgb[col].astype("category")
        X_test_lgb[col] = X_test_lgb[col].astype("category")

    X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    X_test_encoded = pd.get_dummies(X_test, columns=cat_cols, drop_first=True)
    X_encoded, X_test_encoded = X_encoded.align(X_test_encoded, join="left", axis=1, fill_value=0)

    # Save feature structures for manual prediction
    os.makedirs("models", exist_ok=True)
    joblib.dump(list(X.columns), "models/feature_columns.pkl")
    joblib.dump(list(X_encoded.columns), "models/encoded_columns.pkl")
    joblib.dump(cat_cols, "models/cat_cols.pkl")

    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))

    print("\n--- Training 10-Fold Ensemble ---")
    
    cb_models, lgb_models, xgb_models = [], [], []

    for fold, (train_idx, valid_idx) in enumerate(kf.split(X, y_full), 1):
        X_train, y_train = X.iloc[train_idx], y_full.iloc[train_idx]
        X_valid, y_valid = X.iloc[valid_idx], y_full.iloc[valid_idx]

        # 1. CatBoost
        cb = CatBoostClassifier(
            iterations=1800, learning_rate=0.02, depth=7,
            cat_features=cat_cols, eval_metric="Accuracy",
            random_seed=random_state, verbose=0
        )
        cb.fit(X_train, y_train, eval_set=(X_valid, y_valid), early_stopping_rounds=150)
        cb_models.append(cb)

        # 2. LightGBM
        lgb = LGBMClassifier(
            n_estimators=1500, learning_rate=0.018, max_depth=6,
            num_leaves=31, random_state=random_state, verbose=-1
        )
        lgb.fit(X_lgb.iloc[train_idx], y_train, eval_set=[(X_lgb.iloc[valid_idx], y_valid)])
        lgb_models.append(lgb)

        # 3. XGBoost
        xgb = XGBClassifier(
            n_estimators=1200, learning_rate=0.018, max_depth=5,
            random_state=random_state, eval_metric="logloss"
        )
        xgb.fit(X_encoded.iloc[train_idx], y_train, eval_set=[(X_encoded.iloc[valid_idx], y_valid)], verbose=False)
        xgb_models.append(xgb)

        # Ensemble blend validation
        val_cb = cb.predict_proba(X_valid)[:, 1]
        val_lgb = lgb.predict_proba(X_lgb.iloc[valid_idx])[:, 1]
        val_xgb = xgb.predict_proba(X_encoded.iloc[valid_idx])[:, 1]

        blend_val = (val_cb * 0.50) + (val_lgb * 0.30) + (val_xgb * 0.20)
        oof_preds[valid_idx] = blend_val

        # Inference on Test set
        t_cb = cb.predict_proba(X_test)[:, 1]
        t_lgb = lgb.predict_proba(X_test_lgb)[:, 1]
        t_xgb = xgb.predict_proba(X_test_encoded)[:, 1]

        test_preds += ((t_cb * 0.50) + (t_lgb * 0.30) + (t_xgb * 0.20)) / n_splits

        fold_acc = accuracy_score(y_valid, (blend_val > 0.5))
        print(f"Fold {fold} Accuracy: {fold_acc:.5f}")

    cv_acc = accuracy_score(y_full, (oof_preds > 0.5))
    print(f"\nModel Out-of-Fold CV Accuracy: {cv_acc:.5f}")

    # Save models to models/ directory
    print("Saving model artifacts to 'models/' directory...")
    joblib.dump(cb_models, "models/catboost_models.pkl")
    joblib.dump(lgb_models, "models/lightgbm_models.pkl")
    joblib.dump(xgb_models, "models/xgboost_models.pkl")

    # Group Post-Processing
    print("Applying Group-Matching Post-Processing...")
    full_data = pd.concat([X_full, X_test_full], axis=0).reset_index(drop=True)
    full_data["Transported"] = np.nan
    full_data.loc[:len(y_full)-1, "Transported"] = y_full.values

    group_survival = full_data.groupby("GroupID")["Transported"].mean()
    group_count = full_data.groupby("GroupID")["Transported"].count()

    post_test_preds = test_preds.copy()

    for idx, row in X_test_full.reset_index(drop=True).iterrows():
        g_id = row["GroupID"]
        if g_id in group_survival and group_count[g_id] > 1:
            rate = group_survival[g_id]
            if rate == 1.0:
                post_test_preds[idx] = 0.95
            elif rate == 0.0:
                post_test_preds[idx] = 0.05

    return post_test_preds, cv_acc