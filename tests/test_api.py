# -*- coding: utf-8 -*-
"""
API单元测试
"""

import pytest
import requests
import json
import os


BASE_URL = 'http://localhost:5000'


class TestAPI:
    """测试Flask API"""
    
    @pytest.fixture
    def check_server(self):
        """检查服务器是否运行"""
        try:
            response = requests.get(BASE_URL, timeout=5)
            return True
        except:
            pytest.skip("Flask服务器未运行，跳过API测试")
    
    @pytest.fixture
    def sample_data(self):
        """测试数据"""
        return {
            'gender': 'Male',
            'SeniorCitizen': 0,
            'Partner': 'Yes',
            'Dependents': 'No',
            'tenure': 12,
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': 'Fiber optic',
            'OnlineSecurity': 'No',
            'OnlineBackup': 'Yes',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': 'Month-to-month',
            'PaperlessBilling': 'Yes',
            'PaymentMethod': 'Electronic check',
            'MonthlyCharges': 70.0,
            'TotalCharges': 840.0
        }
    
    def test_index(self, check_server):
        """测试首页"""
        response = requests.get(BASE_URL)
        assert response.status_code == 200
    
    def test_predict_success(self, check_server, sample_data):
        """测试成功预测"""
        response = requests.post(f'{BASE_URL}/predict', json=sample_data)
        
        assert response.status_code == 200
        result = response.json()
        
        assert 'churn_prediction' in result
        assert 'churn_probability' in result
        assert 'risk_level' in result
    
    def test_predict_missing_fields(self, check_server):
        """测试缺少字段"""
        incomplete_data = {'tenure': 12}
        
        response = requests.post(f'{BASE_URL}/predict', json=incomplete_data)
        
        assert response.status_code == 400
    
    def test_predict_invalid_data(self, check_server):
        """测试无效数据"""
        invalid_data = {
            'tenure': 'abc',  # 应为数字
            'MonthlyCharges': 70,
            'Contract': 'Month-to-month',
            'InternetService': 'Fiber optic'
        }
        
        response = requests.post(f'{BASE_URL}/predict', json=invalid_data)
        
        # 应该在响应中包含错误信息
        assert response.status_code in [400, 500]
    
    def test_predict_risk_levels(self, check_server, sample_data):
        """测试风险等级"""
        response = requests.post(f'{BASE_URL}/predict', json=sample_data)
        
        assert response.status_code == 200
        result = response.json()
        
        assert result['risk_level'] in ['high', 'medium', 'low']
        
        # 测试概率范围
        assert 0 <= result['churn_probability'] <= 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
