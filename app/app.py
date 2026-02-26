# -*- coding: utf-8 -*-
"""
Flask Web应用 - 电信客户流失预测API
"""

from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os
import time

app = Flask(__name__)

# 配置
app.config['JSON_AS_ASCII'] = False


def load_model():
    """加载模型和预处理器"""
    global model, preprocessor
    
    import sys
    # Add project root to path
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)
    
    model_path = os.path.join(base_dir, 'models', 'best_xgboost_model.pkl')
    preprocessor_path = os.path.join(base_dir, 'models', 'preprocessor.pkl')
    
    print(f"Loading model from: {model_path}")
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    print("Model loaded successfully!")


# 启动时加载模型
try:
    load_model()
except Exception as e:
    print(f"警告: 无法加载模型 - {e}")
    model = None
    preprocessor = None


@app.route('/')
def index():
    """首页"""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """预测接口
    
    接收JSON格式的客户信息，返回流失预测结果
    
    请求体格式:
    {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        ...
    }
    
    响应格式:
    {
        "churn_prediction": 0,
        "churn_probability": 0.25,
        "risk_level": "low",
        "prediction_time_ms": 10.5
    }
    """
    try:
        if model is None:
            return jsonify({'error': '模型未加载'}), 500
        
        # 获取请求数据
        data = request.get_json()
        
        if data is None:
            return jsonify({'error': '无效的请求数据'}), 400
        
        # 验证必需字段
        required_fields = ['tenure', 'MonthlyCharges', 'Contract', 'InternetService']
        missing = [f for f in required_fields if f not in data]
        if missing:
            return jsonify({'error': f'缺少必需字段: {", ".join(missing)}'}), 400
        
        # 记录开始时间
        start_time = time.time()
        
        # 设置默认值
        defaults = {
            'gender': 'Male',
            'SeniorCitizen': 0,
            'Partner': 'No',
            'Dependents': 'No',
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': 'Fiber optic',
            'OnlineSecurity': 'No',
            'OnlineBackup': 'No',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': 'Month-to-month',
            'PaymentMethod': 'Electronic check',
            'TotalCharges': '0'
        }
        # 合并数据
        for key, value in defaults.items():
            if key not in data:
                data[key] = value
        
        # 创建DataFrame
        df = pd.DataFrame([data])
        
        # 创建特征（与训练时一致）
        df = preprocessor.create_features(df)
        
        # 预处理
        try:
            # 确保列顺序与训练时一致
            X = preprocessor.transform(df)
        except Exception as e:
            return jsonify({'error': f'预处理失败: {str(e)}'}), 400
        
        probability = float(model.predict_proba(X)[0][1])
        
        # 使用优化后的阈值(0.3)来提高召回率
        OPTIMAL_THRESHOLD = 0.3
        prediction = 1 if probability >= OPTIMAL_THRESHOLD else 0
        
        # 确定风险等级
        if probability >= 0.5:
            risk_level = 'high'
        elif probability >= 0.3:
            risk_level = 'medium'
        else:
            risk_level = 'low'
        
        # 计算耗时
        elapsed_time = (time.time() - start_time) * 1000  # 转换为毫秒
        
        # 返回结果
        return jsonify({
            'churn_prediction': prediction,
            'churn_probability': round(probability, 4),
            'risk_level': risk_level,
            'prediction_time_ms': round(elapsed_time, 2)
        })
    
    except Exception as e:
        return jsonify({'error': f'预测失败: {str(e)}'}), 500


@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """批量预测接口
    
    接收客户数组，返回批量预测结果
    
    请求体格式:
    {
        "customers": [
            {"tenure": 12, "MonthlyCharges": 70, "Contract": "Month-to-month", "InternetService": "Fiber optic"},
            {"tenure": 24, "MonthlyCharges": 80, "Contract": "One year", "InternetService": "DSL"}
        ]
    }
    
    响应格式:
    {
        "predictions": [
            {"churn_prediction": 0, "churn_probability": 0.25, "risk_level": "low"},
            {"churn_prediction": 1, "churn_probability": 0.78, "risk_level": "high"}
        ],
        "total_count": 2,
        "high_risk_count": 1,
        "batch_time_ms": 125.5
    }
    """
    try:
        if model is None:
            return jsonify({'error': '模型未加载'}), 500
        
        # 获取请求数据
        data = request.get_json()
        
        if data is None or 'customers' not in data:
            return jsonify({'error': '无效的请求数据，需要包含 customers 数组'}), 400
        
        customers = data['customers']
        
        if not isinstance(customers, list):
            return jsonify({'error': 'customers 必须是数组'}), 400
        
        if len(customers) == 0:
            return jsonify({'error': 'customers 数组不能为空'}), 400
        
        # 记录开始时间
        start_time = time.time()
        
        # 默认值
        defaults = {
            'gender': 'Male',
            'SeniorCitizen': 0,
            'Partner': 'No',
            'Dependents': 'No',
            'PhoneService': 'Yes',
            'MultipleLines': 'No',
            'InternetService': 'Fiber optic',
            'OnlineSecurity': 'No',
            'OnlineBackup': 'No',
            'DeviceProtection': 'No',
            'TechSupport': 'No',
            'StreamingTV': 'No',
            'StreamingMovies': 'No',
            'Contract': 'Month-to-month',
        }
        
        # 处理每个客户
        results = []
        high_risk_count = 0
        
        for customer in customers:
            # 过滤掉不需要的字段（如customerID）
            customer = {k: v for k, v in customer.items() if k.lower() not in ['customerid', 'customer_id', 'id']}
            
            # 合并默认值
            merged = dict(defaults)
            merged.update(customer)
        
        for customer in customers:
            # 过滤掉不需要的字段（如customerID）
            customer = {k: v for k, v in customer.items() if k.lower() not in ['customerid', 'customer_id', 'id']}
            
            # 合并默认值
            # 合并默认值
            merged = dict(defaults)
            merged.update(customer)
            
            # 创建DataFrame
            df = pd.DataFrame([merged])
            
            # 创建特征
            df = preprocessor.create_features(df)
            
            # 预处理
            try:
                X = preprocessor.transform(df)
            except Exception as e:
                return jsonify({'error': f'预处理失败: {str(e)}'}), 400
            
            # 预测
            probability = float(model.predict_proba(X)[0][1])
            OPTIMAL_THRESHOLD = 0.3
            prediction = 1 if probability >= OPTIMAL_THRESHOLD else 0
            
            # 风险等级
            if probability >= 0.5:
                risk_level = 'high'
                high_risk_count += 1
            elif probability >= 0.3:
                risk_level = 'medium'
            else:
                risk_level = 'low'
            
            results.append({
                'churn_prediction': prediction,
                'churn_probability': round(probability, 4),
                'risk_level': risk_level
            })
        
        # 计算耗时
        elapsed_time = (time.time() - start_time) * 1000
        
        return jsonify({
            'predictions': results,
            'total_count': len(results),
            'high_risk_count': high_risk_count,
            'batch_time_ms': round(elapsed_time, 2)
        })
    
    except Exception as e:
        return jsonify({'error': f'批量预测失败: {str(e)}'}), 500


@app.route('/health', methods=['GET'])
def health():
    """健康检查"""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None
    })


if __name__ == '__main__':
    print("=" * 50)
    print("电信客户流失预测系统")
    print("=" * 50)
    print("服务地址: http://localhost:5000")
    print("预测接口: http://localhost:5000/predict")
    print("批量预测: http://localhost:5000/predict_batch")
    print("=" * 50)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
