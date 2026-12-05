"""
Preprocessing and Feature Engineering Module.

Builds leak-free Scikit-learn transformation pipelines:
- Missing numerical value handling via median imputation.
- Missing categorical value handling via most frequent imputation.
- Categorical encoding via OneHotEncoder.
- Numerical feature scaling via StandardScaler.
- ColumnTransformer integration.
- Custom domain feature engineering transformer.
"""

from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom Scikit-learn transformer for California Housing feature engineering.
    
    Generates domain-specific features:
    1. bedrooms_ratio: AveBedrms / AveRooms (measures dwelling density/type)
    2. people_per_room: AveOccup / AveRooms (measures crowding)
    3. income_per_room: MedInc / AveRooms (affluence per room capacity)
    4. region_category: Categorical regional segmentation based on geographic coordinates
    """

    def __init__(self, add_geo_region: bool = True):
        self.add_geo_region = add_geo_region
        self.feature_names_in_ = None

    def fit(self, X, y=None):
        # Record input feature names if available
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = list(X.columns)
        return self

    def _determine_region(self, row) -> str:
        lat = row["Latitude"]
        lon = row["Longitude"]
        
        # Bay Area coordinates
        if 37.0 <= lat <= 38.5 and -123.0 <= lon <= -121.5:
            return "Bay_Area"
        # Southern California Coast (Los Angeles / Orange County / San Diego)
        elif 32.5 <= lat <= 34.5 and -119.5 <= lon <= -116.5:
            return "Coastal_SoCal"
        # Central Coast
        elif 34.5 < lat < 37.0 and lon <= -120.0:
            return "Central_Coast"
        # Inland Northern California (Sacramento / Central Valley North)
        elif lat >= 37.0:
            return "Inland_North"
        # Inland Southern California (Inland Empire / Desert / Central Valley South)
        else:
            return "Inland_South"

    def transform(self, X):
        # Create a DataFrame copy to safely engineer features
        if isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            # Fallback if numpy array is passed
            cols = self.feature_names_in_ if self.feature_names_in_ else [
                "MedInc", "HouseAge", "AveRooms", "AveBedrms", 
                "Population", "AveOccup", "Latitude", "Longitude"
            ]
            df = pd.DataFrame(X, columns=cols)

        # Numerical engineered features with numerical safety epsilon
        eps = 1e-6
        df["bedrooms_ratio"] = df["AveBedrms"] / (df["AveRooms"] + eps)
        df["people_per_room"] = df["AveOccup"] / (df["AveRooms"] + eps)
        df["income_per_room"] = df["MedInc"] / (df["AveRooms"] + eps)

        # Categorical engineered feature: Geographic region
        if self.add_geo_region:
            df["region_category"] = df.apply(self._determine_region, axis=1)

        return df


def get_default_feature_lists():
    """
    Returns standard numerical and categorical feature column names
    after feature engineering.
    """
    numerical_features = [
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude",
        "bedrooms_ratio", "people_per_room", "income_per_room"
    ]
    categorical_features = ["region_category"]
    return numerical_features, categorical_features


def create_preprocessor(
    numerical_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None
) -> ColumnTransformer:
    """
    Constructs the ColumnTransformer for preprocessing.
    
    - Numerical Pipeline: SimpleImputer(median) -> StandardScaler()
    - Categorical Pipeline: SimpleImputer(most_frequent) -> OneHotEncoder(handle_unknown='ignore')
    
    Args:
        numerical_features: List of numerical column names.
        categorical_features: List of categorical column names.
        
    Returns:
        Configured ColumnTransformer instance.
    """
    if numerical_features is None or categorical_features is None:
        default_num, default_cat = get_default_feature_lists()
        numerical_features = numerical_features or default_num
        categorical_features = categorical_features or default_cat

    # 1. Numerical Pipeline
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # 2. Categorical Pipeline
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    # 3. Combined ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features)
        ],
        remainder="drop"
    )

    return preprocessor


def build_full_pipeline(
    regressor,
    numerical_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None
) -> Pipeline:
    """
    Builds an end-to-end regression pipeline encapsulating:
    1. Feature Engineering
    2. Preprocessing (Imputation, Scaling, Encoding)
    3. Estimator (Regression model)
    
    This architecture guarantees ZERO data leakage, as all statistics
    are learned strictly on training folds/sets.
    
    Args:
        regressor: Any Scikit-learn compatible regression estimator.
        numerical_features: Optional numerical columns.
        categorical_features: Optional categorical columns.
        
    Returns:
        Complete end-to-end Pipeline.
    """
    preprocessor = create_preprocessor(numerical_features, categorical_features)
    
    pipeline = Pipeline(steps=[
        ("feature_engineer", HousingFeatureEngineer(add_geo_region=True)),
        ("preprocessor", preprocessor),
        ("regressor", regressor)
    ])
    
    return pipeline


if __name__ == "__main__":
    from src.data_loader import load_housing_data, split_features_target
    
    df = load_housing_data()
    X, y = split_features_target(df)
    
    from sklearn.linear_model import Ridge
    test_pipeline = build_full_pipeline(Ridge())
    test_pipeline.fit(X.iloc[:100], y.iloc[:100])
    preds = test_pipeline.predict(X.iloc[100:105])
    print("Preprocessing & Pipeline integration test succeeded!")
    print("Sample test predictions ($100k):", preds)

