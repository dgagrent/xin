# -*- coding: utf-8 -*-
"""
API测试客户端

测试Flask预测API
"""

import requests
import json


# 测试数据
TEST_DATA = {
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


def test_predict():
    """测试预测接口"""
    url = 'http://localhost:5000/predict'
    
    print("正在发送预测请求...")
    print(f"URL: {url}")
    print(f"数据: {json.dumps(TEST_DATA, indent=2)}")
    print("-" * 50)
    
    try:
        response = requests.post(url, json=TEST_DATA, timeout=30)
        
        print(f"状态码: {response.status_code}")
        print("-" * 50)
        
        if response.status_code == 200:
            result = response.json()
            print("响应结果:")
            print(json.dumps(result, indent=2, ensure_ascii=False))
            
            # 验证响应格式
            assert 'churn_prediction' in result, "缺少churn_prediction字段"
            assert 'churn_probability' in result, "缺少churn_probability字段"
            assert 'risk_level' in result, "缺少risk_level字段"
            assert result['churn_prediction'] in [0, 1], "churn_prediction应为0或1"
            assert result['risk_level'] in ['high', 'medium', 'low'], "risk_level应为high/medium/low"
            
            print("-" * 50)
            print("✓ API测试通过!")
            return True
        else:
            print(f"请求失败: {response.text}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("错误: 无法连接到API服务器")
        print("请确保已运行: python app/app.py")
        return False
    except Exception as e:
        print(f"错误: {str(e)}")
        return False


def test_index():
    """测试首页"""
    url = 'http://localhost:5000/'
    
    try:
        response = requests.get(url, timeout=10)
        print(f"首页状态码: {response.status_code}")
        
        if response.status_code == 200:
            print("✓ 首页访问正常!")
            return True
        return False
        
    except Exception as e:
        print(f"首页测试失败: {str(e)}")
        return False


if __name__ == '__main__':
    print("=" * 50)
    print("Flask API 测试")
    print("=" * 50)
    
    # 测试首页
    test_index()
    print()
    
    # 测试预测接口
    test_predict()
