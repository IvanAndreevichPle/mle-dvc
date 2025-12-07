# scripts/fit.py

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from category_encoders import CatBoostEncoder
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from catboost import CatBoostClassifier
import yaml
import os
import joblib

# обучение модели
def fit_model():
    # Прочитайте файл с гиперпараметрами params.yaml
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)
    
    # загрузите результат предыдущего шага: initial_data.csv
    data = pd.read_csv('data/initial_data.csv', index_col=params['index_col'])
    
    # реализуйте основную логику шага с использованием гиперпараметров
    
    # Определение признаков
    cat_features = data.select_dtypes(include='object')
    potential_binary_features = cat_features.nunique() == 2
    
    binary_cat_features = cat_features[potential_binary_features[potential_binary_features].index]
    other_cat_features = cat_features[potential_binary_features[~potential_binary_features].index]
    num_features = data.select_dtypes(['float'])
    
    # Создание preprocessor
    preprocessor = ColumnTransformer(
        [
            ('binary', OneHotEncoder(drop=params['one_hot_drop']), binary_cat_features.columns.tolist()),
            ('cat', CatBoostEncoder(), other_cat_features.columns.tolist()),
            ('num', StandardScaler(), num_features.columns.tolist())
        ],
        remainder='drop',
        verbose_feature_names_out=False
    )
    
    # Создание модели
    model = CatBoostClassifier(
        auto_class_weights=params['auto_class_weights'],
        verbose=False
    )
    
    # Создание и обучение pipeline
    pipeline = Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('model', model)
        ]
    )
    
    X_train = data.drop(columns=[params['target_col']])
    y_train = data[params['target_col']]
    
    pipeline.fit(X_train, y_train)
    
    # сохраните обученную модель в models/fitted_model.pkl
    os.makedirs('models', exist_ok=True)
    joblib.dump(pipeline, 'models/fitted_model.pkl')

if __name__ == '__main__':
    fit_model()
