from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import numpy as np

def create_full_pipeline():
    num_features = [
        "housing_median_age", 
        "total_rooms", 
        "total_bedrooms", 
        "population", 
        "households", 
        "median_income"
    ]

    cat_features = ["ocean_proximity"]
    pass_features = ['longitude', 'latitude']

    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy="median")), 
        ('scaler', StandardScaler())                    
    ])
    
    cat_pipeline = Pipeline([
        ('one_hot_encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_features),
            ("cat", cat_pipeline, cat_features),
            ("pass", 'passthrough', pass_features) 
        ],
        remainder='drop'
    )
    
    return preprocessor

if __name__ == '__main__':
    print("Modul preprocessing.py berhasil dimuat.")