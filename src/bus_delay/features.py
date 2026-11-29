"""
Feature engineering and pipeline definition for Bhopal City Bus Delay.

Author / Contributor: Brajraj Mahajan (S24CSEU2543)
Stage: Stage 2 - Data Cleaning, Model Training & MLflow
Group: G025 | Problem: MP094
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from bus_delay.config import load_params


def get_feature_names() -> dict[str, list[str]]:
    """Return dictionary of numeric and categorical feature names."""
    params = load_params()
    return {
        "numeric": params["features"]["numeric"],
        "categorical": params["features"]["categorical"],
        "all": params["features"]["all"]
    }


def build_preprocessor() -> ColumnTransformer:
    """
    Build scikit-learn ColumnTransformer:
    - Numeric features: SimpleImputer(strategy='median') + StandardScaler()
    - Categorical features: OneHotEncoder(handle_unknown='ignore')
    """
    feats = get_feature_names()
    numeric_features = feats["numeric"]
    categorical_features = feats["categorical"]
    
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )
    return preprocessor


def create_pipeline(regressor) -> Pipeline:
    """
    Combine preprocessor and regressor into a unified pipeline.
    
    The pipeline accepts a raw DataFrame containing the 8 feature columns
    and outputs predictions in minutes.
    """
    preprocessor = build_preprocessor()
    model_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", regressor)
    ])
    return model_pipeline
