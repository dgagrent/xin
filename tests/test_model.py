# -*- coding: utf-8 -*-
"""
模型训练单元测试
"""

import pytest
import pandas as pd
import numpy as np
import os
import joblib


class TestModelTraining:
    """测试模型训练"""
    
    @pytest.fixture
    def check_data_exists(self):
        """检查测试数据是否存在"""
        required_files = [
            'data/processed/X_train.csv',
            'data/processed/X_test.csv',
            'data/processed/y_train.csv',
            'data/processed/y_test.csv'
        ]
        
        for f in required_files:
            if not os.path.exists(f):
                pytest.skip(f"测试数据不存在: {f}")
        
        return True
    
    def test_data_load(self, check_data_exists):
        """测试数据加载"""
        X_train = pd.read_csv('data/processed/X_train.csv')
        X_test = pd.read_csv('data/processed/X_test.csv')
        y_train = pd.read_csv('data/processed/y_train.csv').iloc[:, 0]
        y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]
        
        assert len(X_train) > 0
        assert len(X_test) > 0
        assert len(y_train) > 0
        assert len(y_test) > 0
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)
    
    def test_model_file_exists(self):
        """测试模型文件是否存在"""
        if not os.path.exists('models/best_xgboost_model.pkl'):
            pytest.skip("模型文件不存在，跳过测试")
        
        assert os.path.exists('models/best_xgboost_model.pkl')
    
    def test_model_predict(self, check_data_exists):
        """测试模型预测"""
        if not os.path.exists('models/best_xgboost_model.pkl'):
            pytest.skip("模型文件不存在，跳过测试")
        
        model = joblib.load('models/best_xgboost_model.pkl')
        X = pd.read_csv('data/processed/X_test.csv')
        
        y_pred = model.predict(X)
        
        assert len(y_pred) == len(X)
        assert all(p in [0, 1] for p in y_pred)
    
    def test_model_predict_proba(self, check_data_exists):
        """测试模型概率预测"""
        if not os.path.exists('models/best_xgboost_model.pkl'):
            pytest.skip("模型文件不存在，跳过测试")
        
        model = joblib.load('models/best_xgboost_model.pkl')
        X = pd.read_csv('data/processed/X_test.csv')
        
        y_proba = model.predict_proba(X)
        
        assert y_proba.shape[0] == len(X)
        assert y_proba.shape[1] == 2
        assert all(0 <= p <= 1 for row in y_proba for p in row)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
