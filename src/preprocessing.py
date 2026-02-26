# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os


class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.smote = SMOTE(random_state=42, sampling_strategy='minority')
        self.feature_names = None
        self.categorical_cols = []
        self.numeric_cols = []
        self._is_fitted = False
    
    def fit(self, df):
        df = df.copy()
        
        if 'customerID' in df.columns:
            df = df.drop('customerID', axis=1)
        
        if 'Churn' in df.columns:
            X = df.drop('Churn', axis=1)
        else:
            X = df
        
        if 'TotalCharges' in X.columns:
            X['TotalCharges'] = pd.to_numeric(X['TotalCharges'], errors='coerce')
        
        self.categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        self.numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        # Fit scaler on numeric columns
        if self.numeric_cols:
            self.scaler.fit(X[self.numeric_cols])
        
        # Save feature names after encoding
        X_encoded = X.copy()
        if self.categorical_cols:
            X_encoded = pd.get_dummies(X_encoded, columns=self.categorical_cols, drop_first=True)
        self.feature_names = X_encoded.columns.tolist()
        
        self._is_fitted = True
        return self
    
    def transform(self, df):
        if not self._is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        df = df.copy()
        
        if 'customerID' in df.columns:
            df = df.drop('customerID', axis=1)
        
        if 'Churn' in df.columns:
            y = df['Churn'].copy()
            X = df.drop('Churn', axis=1)
        else:
            y = None
            X = df
        
        # Convert TotalCharges
        if 'TotalCharges' in X.columns:
            X['TotalCharges'] = pd.to_numeric(X['TotalCharges'], errors='coerce')
        
        # Fill missing values with median/mode
        for col in X.select_dtypes(include=['int64', 'float64']).columns:
            if X[col].isnull().any():
                X[col] = X[col].fillna(X[col].median())
        
        for col in X.select_dtypes(include=['object']).columns:
            if X[col].isnull().any():
                X[col] = X[col].fillna(X[col].mode()[0])
        
        # One-hot encode
        cat_cols = X.select_dtypes(include=['object']).columns.tolist()
        if cat_cols:
            X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
        
        # Apply manual scaling using saved parameters
        if hasattr(self.scaler, 'scale_') and hasattr(self.scaler, 'mean_'):
            for i, col in enumerate(self.numeric_cols):
                if col in X.columns:
                    # Manual standardization: (x - mean) / std
                    X[col] = (X[col] - self.scaler.mean_[i]) / self.scaler.scale_[i]
        
        # Align features
        if self.feature_names is not None:
            for col in self.feature_names:
                if col not in X.columns:
                    X[col] = 0
            X = X[self.feature_names]
        
        if y is not None:
            if y.dtype == 'object':
                y = y.map({'Yes': 1, 'No': 0})
            return X, y
        
        return X
    
    def fit_transform(self, df):
        df = self.create_features(df)
        self.fit(df)
        return self.transform(df)
    
    def create_features(self, df):
        df = df.copy()
        
        # 转换数值类型
        if 'tenure' in df.columns:
            df['tenure'] = pd.to_numeric(df['tenure'], errors='coerce').fillna(0)
        
        if 'MonthlyCharges' in df.columns:
            df['MonthlyCharges'] = pd.to_numeric(df['MonthlyCharges'], errors='coerce').fillna(0)
        
        if 'TotalCharges' in df.columns:
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
        
        if 'SeniorCitizen' in df.columns:
            df['SeniorCitizen'] = pd.to_numeric(df['SeniorCitizen'], errors='coerce').fillna(0)
        
        # 创建TenureGroup
        if 'tenure' in df.columns:
            df['TenureGroup'] = pd.cut(df['tenure'], bins=[-1, 12, 24, 48, 100], labels=[0, 1, 2, 3]).astype(int)
        
        if 'TotalCharges' in df.columns and 'tenure' in df.columns:
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
            df['AvgMonthlyCharge'] = df['TotalCharges'] / (df['tenure'] + 1)
        
        service_cols = ['PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 
                       'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
        existing = [c for c in service_cols if c in df.columns]
        
        if existing:
            df['NumServices'] = df.apply(
                lambda row: sum(1 for c in existing if str(row.get(c, '')) in ['Yes', 'Fiber optic', 'DSL']), axis=1
            )
        
        return df
    
    def apply_smote(self, X, y):
        return self.smote.fit_resample(X, y)
    
    def split_data(self, X, y, test_size=0.3, random_state=42):
        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    
    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
    
    @classmethod
    def load(cls, filepath):
        return joblib.load(filepath)


def run_preprocessing():
    from src.preprocessing import DataPreprocessor
    
    print("Loading data...")
    df = pd.read_csv('data/raw/telco_churn.csv')
    print(f"Original shape: {df.shape}")
    
    print("Preprocessing...")
    preprocessor = DataPreprocessor()
    df = preprocessor.create_features(df)
    X, y = preprocessor.fit_transform(df)
    print(f"Processed shape: {X.shape}")
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y, test_size=0.3)
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    print("Applying SMOTE...")
    X_train_resampled, y_train_resampled = preprocessor.apply_smote(X_train, y_train)
    print(f"SMOTE Train: {X_train_resampled.shape}")
    
    print("Saving data...")
    os.makedirs('data/processed', exist_ok=True)
    X_train_resampled.to_csv('data/processed/X_train.csv', index=False)
    X_test.to_csv('data/processed/X_test.csv', index=False)
    y_train_resampled.to_csv('data/processed/y_train.csv', index=False)
    y_test.to_csv('data/processed/y_test.csv', index=False)
    
    os.makedirs('models', exist_ok=True)
    preprocessor.save('models/preprocessor.pkl')
    
    print("Done!")


if __name__ == '__main__':
    run_preprocessing()
