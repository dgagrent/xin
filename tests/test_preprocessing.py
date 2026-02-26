# -*- coding: utf-8 -*-
"""
预处理模块单元测试
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocessing import DataPreprocessor


class TestDataPreprocessor:
    """测试DataPreprocessor类"""
    
    @pytest.fixture
    def sample_data(self):
        """创建测试数据"""
        return pd.DataFrame({
            'customerID': ['C1', 'C2', 'C3', 'C4', 'C5'],
            'tenure': [1, 2, 3, 4, 5],
            'MonthlyCharges': [30, 40, 50, 60, 70],
            'TotalCharges': ['30', '40', '50', '60', '70'],
            'gender': ['Male', 'Female', 'Male', 'Female', 'Male'],
            'Contract': ['Month-to-month', 'One year', 'Two year', 'Month-to-month', 'One year'],
            'Churn': ['Yes', 'No', 'No', 'Yes', 'No']
        })
    
    def test_fit(self, sample_data):
        """测试fit方法"""
        preprocessor = DataPreprocessor()
        preprocessor.fit(sample_data)
        
        assert len(preprocessor.numeric_cols) > 0
        assert len(preprocessor.categorical_cols) >= 0
        assert preprocessor._is_fitted is True
    
    def test_transform(self, sample_data):
        """测试transform方法"""
        preprocessor = DataPreprocessor()
        X, y = preprocessor.fit_transform(sample_data)
        
        assert X.shape[0] == 5
        assert len(y) == 5
        assert X.shape[1] > 0
    
    def test_create_features(self, sample_data):
        """测试特征工程"""
        preprocessor = DataPreprocessor()
        df = preprocessor.create_features(sample_data)
        
        # 检查是否创建了新特征
        assert 'TenureGroup' in df.columns or 'AvgMonthlyCharge' in df.columns or 'NumServices' in df.columns
    
    def test_split_data(self, sample_data):
        """测试数据拆分"""
        preprocessor = DataPreprocessor()
        X, y = preprocessor.fit_transform(sample_data)
        
        X_train, X_test, y_train, y_test = preprocessor.split_data(X, y, test_size=0.3)
        
        assert len(X_train) + len(X_test) == len(X)
        assert len(y_train) + len(y_test) == len(y)
    
    def test_smote(self):
        """测试SMOTE过采样"""
        X = pd.DataFrame({
            'a': [1, 2, 3, 4, 5, 6],
            'b': [6, 5, 4, 3, 2, 1]
        })
        y = pd.Series([0, 0, 0, 1, 1, 1])
        
        preprocessor = DataPreprocessor()
        X_res, y_res = preprocessor.apply_smote(X, y)
        
        # SMOTE后样本数应增加
        assert len(X_res) >= len(X)
    
    def test_missing_values(self):
        """测试缺失值处理"""
        df = pd.DataFrame({
            'customerID': ['C1', 'C2', 'C3'],
            'tenure': [1, np.nan, 3],
            'MonthlyCharges': [30, 40, 50],
            'TotalCharges': ['30', '40', '50'],
            'gender': ['Male', 'Female', np.nan],
            'Churn': ['Yes', 'No', 'No']
        })
        
        preprocessor = DataPreprocessor()
        X, y = preprocessor.fit_transform(df)
        
        # 检查是否还有缺失值
        assert X.isnull().sum().sum() == 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
