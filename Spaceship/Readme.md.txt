# 🚀 Spaceship Titanic - High Accuracy ML Ensemble Pipeline

This project provides an end-to-end Machine Learning pipeline designed to predict whether a passenger was transported to an alternate dimension during the Spaceship Titanic collision.

By combining domain-specific feature engineering, group-level relational imputations, a blended ensemble of gradient boosted trees (**CatBoost**, **LightGBM**, **XGBoost**), and group post-processing, this model achieves **85%+ Accuracy**.

---

## 📁 Project Structure

```text
spaceship_titanic/
│
├── data/                       # Place input Kaggle dataset CSVs here
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
│
├── src/                       # Modular source code
│   ├── __init__.py
│   ├── data_processing.py      # Missing value imputation & domain rules
│   ├── feature_engineering.py  # Feature extraction & categorical encoding
│   ├── models.py              # Stratified K-Fold ensemble training & post-processing
│   └── utils.py               # Helper functions & submission generator
│
├── models/                    # Serialized model artifacts & metadata (.pkl)
│   ├── cat_cols.pkl
│   ├── catboost_models.pkl
│   ├── encoded_columns.pkl
│   ├── feature_columns.pkl
│   ├── lightgbm_models.pkl
│   └── xgboost_models.pkl
│
├── output/                    # Generated predictions for Kaggle submission
│   └── submission.csv
│
├── main.py                    # Main pipeline entrypoint
├── predict_manual.py          # Script for making predictions on custom inputs
└── requirements.txt           # Python dependencies


python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

Train model 
python main.py

Run manual 
python predict.py