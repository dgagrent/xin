# 电信客户流失预测系统 - 实现计划

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 构建完整的电信客户流失预测系统，包含数据探索、特征工程、模型训练、API部署和Web界面

**Architecture:** 模块化架构，数据处理、模型训练、评估、部署分离，通过主脚本统一调度

**Tech Stack:** Python 3.9-3.11, pandas, scikit-learn, xgboost, imbalanced-learn, flask, shap, matplotlib

---

## 阶段1: 数据探索性分析

### Task 1.1: 创建数据探索Notebook

**Files:**
- Create: `notebooks/01_data_exploration.ipynb`

**Step 1: 创建notebook结构**
```python
# notebooks/01_data_exploration.ipynb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建输出目录
os.makedirs('results/figures', exist_ok=True)

# 加载数据
df = pd.read_csv('data/raw/telco_churn.csv')
```

**Step 2: 初步探索**
```python
# 显示前5行
print("数据形状:", df.shape)
print("\n列名:", df.columns.tolist())
print("\n数据类型:\n", df.dtypes)
print("\n前5行:\n", df.head())

# 缺失值检查
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
print("\n缺失值统计:\n", pd.DataFrame({'数量': missing, '比例%': missing_pct}))
```

**Step 3: 目标变量处理**
```python
# 转换目标变量
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
churn_rate = df['Churn'].mean() * 100
print(f"\n流失率: {churn_rate:.2f}%")

# 绘制饼图
plt.figure(figsize=(8, 6))
df['Churn'].value_counts().plot.pie(
    autopct='%1.1f%%', 
    labels=['No Churn', 'Churn'],
    colors=['#2ecc71', '#e74c3c']
)
plt.title('Customer Churn Distribution')
plt.savefig('results/figures/churn_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
```

**Step 4: 数值特征统计**
```python
# 描述性统计
numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
print("\n数值特征统计:\n", df[numeric_cols].describe())
```

**Step 5: 分类特征频次**
```python
# 分类特征
cat_cols = ['gender', 'Contract', 'PaymentMethod', 'InternetService']
for col in cat_cols:
    print(f"\n{col}分布:\n", df[col].value_counts())
```

**Step 6: 可视化**
```python
# tenure分布（按Churn分组）
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
df[df['Churn']==0]['tenure'].hist(alpha=0.6, label='No Churn', bins=20)
df[df['Churn']==1]['tenure'].hist(alpha=0.6, label='Churn', bins=20)
plt.xlabel('Tenure (months)')
plt.legend()

plt.subplot(1, 2, 2)
df[df['Churn']==0]['MonthlyCharges'].hist(alpha=0.6, label='No Churn', bins=20)
df[df['Churn']==1]['MonthlyCharges'].hist(alpha=0.6, label='Churn', bins=20)
plt.xlabel('Monthly Charges')
plt.legend()
plt.savefig('results/figures/numeric_distribution.png', dpi=150, bbox_inches='tight')
plt.close()

# 相关性热力图
plt.figure(figsize=(10, 8))
numeric_df = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']]
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.savefig('results/figures/correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()

# 箱线图
plt.figure(figsize=(8, 6))
df.boxplot(column='MonthlyCharges', by='Churn')
plt.title('Monthly Charges by Churn')
plt.savefig('results/figures/monthly_charges_boxplot.png', dpi=150, bbox_inches='tight')
plt.close()
```

**Step 7: 保存摘要**
```python
# 保存到results/summary.txt
with open('results/summary.txt', 'w', encoding='utf-8') as f:
    f.write("=== 数据探索性分析摘要 ===\n\n")
    f.write(f"数据形状: {df.shape}\n")
    f.write(f"流失率: {churn_rate:.2f}%\n\n")
    f.write("数值特征统计:\n")
    f.write(str(df[numeric_cols].describe()))
```

**Step 8: 运行验证**
运行: `jupyter nbconvert notebooks/01_data_exploration.ipynb --to python --stdout > src/test_exploration.py 2>&1`
预期: 脚本可执行，无语法错误

---

## 阶段2: 数据预处理与特征工程

### Task 2.1: 创建数据预处理类

**Files:**
- Create: `src/preprocessing.py`

**Step 1: 基础结构**
```python
# src/preprocessing.py
"""
数据预处理模块
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
import joblib
import os


class DataPreprocessor:
    """数据预处理类"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer_median = SimpleImputer(strategy='median')
        self.imputer_mode = SimpleImputer(strategy='most_frequent')
        self.smote = SMOTE(random_state=42)
        self.feature_names = None
        self.categorical_cols = []
        self.numeric_cols = []
```

**Step 2: fit方法**
```python
    def fit(self, df):
        """拟合预处理参数"""
        # 识别列类型
        self.categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        # 移除customerID
        if 'customerID' in self.categorical_cols:
            self.categorical_cols.remove('customerID')
        
        self.numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        if 'Churn' in self.numeric_cols:
            self.numeric_cols.remove('Churn')
        
        return self
```

**Step 3: transform方法**
```python
    def transform(self, df):
        """应用预处理转换"""
        df = df.copy()
        
        # 处理TotalCharges
        if 'TotalCharges' in df.columns:
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        
        # 分离特征和目标
        if 'Churn' in df.columns:
            y = df['Churn'].copy()
            X = df.drop(['Churn', 'customerID'], axis=1)
        else:
            y = None
            X = df.drop(['customerID'], axis=1, errors='ignore')
        
        # 更新列列表
        self.categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
        self.numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        # 填充数值缺失值
        if self.numeric_cols:
            X[self.numeric_cols] = self.imputer_median.fit_transform(X[self.numeric_cols])
        
        # 填充分类缺失值
        if self.categorical_cols:
            X[self.categorical_cols] = self.imputer_mode.fit_transform(X[self.categorical_cols])
        
        # 独热编码
        X = pd.get_dummies(X, columns=self.categorical_cols, drop_first=True)
        
        # 标准化
        X[self.numeric_cols] = self.scaler.fit_transform(X[self.numeric_cols])
        
        self.feature_names = X.columns.tolist()
        
        if y is not None:
            return X, y
        return X
```

**Step 4: 特征工程方法**
```python
    def create_features(self, df):
        """创建新特征"""
        df = df.copy()
        
        # TenureGroup: 在网时长分组
        df['TenureGroup'] = pd.cut(df['tenure'], 
                                   bins=[0, 12, 24, 48, 72], 
                                   labels=['0-12', '12-24', '24-48', '48+'])
        
        # AvgMonthlyCharge: 平均月费用
        df['AvgMonthlyCharge'] = df['TotalCharges'] / (df['tenure'] + 1)
        
        # HasMultipleServices: 是否有多项服务
        service_cols = ['PhoneService', 'MultipleLines', 'InternetService',
                       'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                       'TechSupport', 'StreamingTV', 'StreamingMovies']
        existing_service_cols = [c for c in service_cols if c in df.columns]
        df['NumServices'] = df[existing_service_cols].apply(
            lambda x: sum(x.isin(['Yes', 'Fiber optic', 'DSL'])), axis=1
        )
        
        return df
```

**Step 5: SMOTE方法**
```python
    def apply_smote(self, X, y):
        """应用SMOTE过采样"""
        X_resampled, y_resampled = self.smote.fit_resample(X, y)
        return X_resampled, y_resampled
```

**Step 6: split_data方法**
```python
    def split_data(self, X, y, test_size=0.3, random_state=42):
        """拆分训练集和测试集"""
        return train_test_split(
            X, y, test_size=test_size, 
            random_state=random_state, 
            stratify=y
        )
```

**Step 7: fit_transform方法**
```python
    def fit_transform(self, df):
        """拟合并转换"""
        df = self.create_features(df)
        return self.fit(df).transform(df)
```

### Task 2.2: 创建预处理运行脚本

**Files:**
- Create: `src/run_preprocessing.py`

**Step 1: 主逻辑**
```python
# src/run_preprocessing.py
"""预处理流程运行脚本"""

import pandas as pd
import os
from src.preprocessing import DataPreprocessor

# 加载数据
df = pd.read_csv('data/raw/telco_churn.csv')
print(f"原始数据形状: {df.shape}")

# 创建预处理器
preprocessor = DataPreprocessor()

# 执行预处理
X, y = preprocessor.fit_transform(df)
print(f"预处理后特征形状: {X.shape}")

# 拆分数据集
X_train, X_test, y_train, y_test = preprocessor.split_data(X, y, test_size=0.3)
print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")

# 应用SMOTE
X_train_resampled, y_train_resampled = preprocessor.apply_smote(X_train, y_train)
print(f"SMOTE后训练集: {X_train_resampled.shape}")

# 保存处理后的数据
os.makedirs('data/processed', exist_ok=True)
X_train_resampled.to_csv('data/processed/X_train.csv', index=False)
X_test.to_csv('data/processed/X_test.csv', index=False)
y_train_resampled.to_csv('data/processed/y_train.csv', index=False)
y_test.to_csv('data/processed/y_test.csv', index=False)

# 保存预处理器
joblib.dump(preprocessor, 'models/preprocessor.pkl')
print("预处理完成，数据已保存")
```

**Step 2: 运行验证**
运行: `python src/run_preprocessing.py`
预期: 生成data/processed/目录下的CSV文件和models/preprocessor.pkl

---

## 阶段3: 模型训练

### Task 3.1: 基线模型训练

**Files:**
- Create: `src/train_baseline.py`

**Step 1: 导入和加载数据**
```python
# src/train_baseline.py
"""基线模型训练脚本"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, roc_auc_score, roc_curve
)
import joblib
import os

# 加载预处理后的数据
X_train = pd.read_csv('data/processed/X_train.csv')
X_test = pd.read_csv('data/processed/X_test.csv')
y_train = pd.read_csv('data/processed/y_train.csv').iloc[:, 0]
y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]
```

**Step 2: 训练模型**
```python
# 定义模型
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
}

# 训练和评估
results = {}
for name, model in models.items():
    print(f"\n训练 {name}...")
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    results[name] = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'auc_roc': roc_auc_score(y_test, y_proba),
        'model': model,
        'y_proba': y_proba
    }
    
    print(f"  Accuracy: {results[name]['accuracy']:.4f}")
    print(f"  AUC-ROC: {results[name]['auc_roc']:.4f}")
```

**Step 3: 绘制ROC曲线**
```python
# ROC曲线
plt.figure(figsize=(10, 8))
for name, result in results.items():
    fpr, tpr, _ = roc_curve(y_test, result['y_proba'])
    plt.plot(fpr, tpr, label=f"{name} (AUC={result['auc_roc']:.4f})")

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves Comparison')
plt.legend()
plt.savefig('results/figures/roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
```

**Step 4: 保存结果**
```python
# 保存评估指标到CSV
metrics_df = pd.DataFrame({
    'Model': list(results.keys()),
    'Accuracy': [r['accuracy'] for r in results.values()],
    'Precision': [r['precision'] for r in results.values()],
    'Recall': [r['recall'] for r in results.values()],
    'F1': [r['f1'] for r in results.values()],
    'AUC-ROC': [r['auc_roc'] for r in results.values()]
})
metrics_df.to_csv('results/baseline_metrics.csv', index=False)

# 保存最佳模型
best_model_name = max(results, key=lambda x: results[x]['auc_roc'])
joblib.dump(results[best_model_name]['model'], 'models/baseline_model.pkl')
print(f"\n最佳模型: {best_model_name}")
```

### Task 3.2: XGBoost超参数调优

**Files:**
- Create: `src/tune_xgboost.py`

**Step 1: 导入和加载数据**
```python
# src/tune_xgboost.py
"""XGBoost超参数调优脚本"""

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
import optuna
from optuna.samplers import TPESampler
import joblib
import warnings
warnings.filterwarnings('ignore')

# 加载数据
X_train = pd.read_csv('data/processed/X_train.csv')
y_train = pd.read_csv('data/processed/y_train.csv').iloc[:, 0]
```

**Step 2: 定义目标函数**
```python
def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'random_state': 42,
        'use_label_encoder': False,
        'eval_metric': 'logloss'
    }
    
    model = XGBClassifier(**params)
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
    
    return scores.mean()
```

**Step 3: 运行优化**
```python
# 运行Optuna优化
optuna.logging.set_verbosity(optuna.logging.WARNING)
sampler = TPESampler(seed=42)
study = optuna.create_study(direction='maximize', sampler=sampler)

study.optimize(objective, n_trials=50, show_progress_bar=True)

print(f"\n最佳AUC: {study.best_value:.4f}")
print(f"最佳参数: {study.best_params}")
```

**Step 4: 保存结果**
```python
# 使用最佳参数训练最终模型
best_params = study.best_params
best_params['random_state'] = 42
best_params['use_label_encoder'] = False
best_params['eval_metric'] = 'logloss'

final_model = XGBClassifier(**best_params)
final_model.fit(X_train, y_train)

# 保存模型
joblib.dump(final_model, 'models/best_xgboost_model.pkl')

# 保存调优历史
history_df = pd.DataFrame([
    {'trial': t.number, 'value': t.value, **t.params}
    for t in study.trials
])
history_df.to_csv('results/tuning_history.csv', index=False)

print("模型已保存到 models/best_xgboost_model.pkl")
```

---

## 阶段4: 模型评估与解释

### Task 4.1: 模型评估脚本

**Files:**
- Create: `src/evaluate_model.py`

**Step 1: 加载模型和数据**
```python
# src/evaluate_model.py
"""模型评估与SHAP解释脚本"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import shap

# 加载模型和数据
model = joblib.load('models/best_xgboost_model.pkl')
X_test = pd.read_csv('data/processed/X_test.csv')
y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]

# 预测
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]
```

**Step 2: 分类报告和混淆矩阵**
```python
# 生成分类报告
report = classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'])
print("分类报告:")
print(report)

# 保存分类报告
with open('results/classification_report.txt', 'w') as f:
    f.write("=== 分类报告 ===\n\n")
    f.write(report)
    f.write("\n\n=== 混淆矩阵 ===\n\n")
    f.write(str(confusion_matrix(y_test, y_pred)))
```

**Step 3: 特征重要性**
```python
# 特征重要性
importance = pd.DataFrame({
    'feature': X_test.columns,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

# 绘制特征重要性
plt.figure(figsize=(12, 8))
top_20 = importance.head(20)
plt.barh(range(len(top_20)), top_20['importance'].values)
plt.yticks(range(len(top_20)), top_20['feature'].values)
plt.xlabel('Feature Importance')
plt.title('Top 20 Feature Importances')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('results/figures/feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
```

**Step 4: SHAP分析**
```python
# SHAP分析
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

# SHAP摘要图
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig('results/figures/shap_summary.png', dpi=150, bbox_inches='tight')
plt.close()

# SHAP依赖图（对最重要的特征）
top_features = importance['feature'].head(5).tolist()
for feat in top_features[:3]:
    plt.figure(figsize=(10, 6))
    shap.dependence_plot(feat, shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig(f'results/figures/shap_dependence_{feat}.png', dpi=150, bbox_inches='tight')
    plt.close()

# 保存SHAP值
joblib.dump(shap_values, 'results/shap_values.pkl')

# 输出最重要的5个特征
print("\n最重要的5个特征:")
for i, row in importance.head(5).iterrows():
    direction = "正向" if row['importance'] > 0 else "负向"
    print(f"  {row['feature']}: {row['importance']:.4f}")
```

---

## 阶段5: Flask API开发

### Task 5.1: Flask应用

**Files:**
- Create: `app/app.py`

**Step 1: Flask基础结构**
```python
# app/app.py
"""Flask Web应用"""

from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# 加载模型和预处理器
model = joblib.load('../models/best_xgboost_model.pkl')
preprocessor = joblib.load('../models/preprocessor.pkl')

# 特征列（与训练时一致）
FEATURE_COLS = []  # 将在首次加载时设置
```

**Step 2: 根路由**
```python
@app.route('/')
def index():
    """首页"""
    return render_template('index.html')
```

**Step 3: 预测路由**
```python
@app.route('/predict', methods=['POST'])
def predict():
    """预测接口"""
    try:
        data = request.get_json()
        
        # 验证必需字段
        required_fields = ['tenure', 'MonthlyCharges', 'Contract', 'InternetService']
        missing = [f for f in required_fields if f not in data]
        if missing:
            return jsonify({'error': f'缺少必需字段: {missing}'}), 400
        
        # 创建DataFrame
        df = pd.DataFrame([data])
        
        # 预处理
        X = preprocessor.transform(df)
        
        # 预测
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0][1]
        
        # 风险等级
        if probability >= 0.5:
            risk_level = 'high'
        elif probability >= 0.3:
            risk_level = 'medium'
        else:
            risk_level = 'low'
        
        return jsonify({
            'churn_prediction': int(prediction),
            'churn_probability': round(float(probability), 4),
            'risk_level': risk_level
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
```

### Task 5.2: API测试脚本

**Files:**
- Create: `app/test_api.py`

**Step 1: 测试代码**
```python
# app/test_api.py
"""API测试客户端"""

import requests
import json

# 测试数据
test_data = {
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

# 发送请求
response = requests.post('http://localhost:5000/predict', json=test_data)

# 打印结果
print("状态码:", response.status_code)
print("响应:", json.dumps(response.json(), indent=2))
```

---

## 阶段6: Web前端界面

### Task 6.1: HTML前端

**Files:**
- Create: `app/templates/index.html`

**Step 1: HTML结构**
```html
<!-- app/templates/index.html -->
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>客户流失预测系统</title>
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
    <style>
        .result-high { background-color: #ffcccc; border-left: 4px solid #dc3545; }
        .result-medium { background-color: #fff3cd; border-left: 4px solid #ffc107; }
        .result-low { background-color: #d4edda; border-left: 4px solid #28a745; }
    </style>
</head>
<body class="bg-light">
    <div class="container py-5">
        <h1 class="text-center mb-5">电信客户流失预测系统</h1>
        
        <div class="row">
            <div class="col-md-8 offset-md-2">
                <div class="card">
                    <div class="card-body">
                        <form id="predictForm">
                            <!-- 基本信息 -->
                            <h5 class="card-title">客户信息</h5>
                            <div class="row mb-3">
                                <div class="col-md-6">
                                    <label class="form-label">在网时长 (月)</label>
                                    <input type="number" class="form-control" name="tenure" value="12" required>
                                </div>
                                <div class="col-md-6">
                                    <label class="form-label">月费用</label>
                                    <input type="number" class="form-control" name="MonthlyCharges" value="70" step="0.01" required>
                                </div>
                            </div>
                            
                            <!-- 合同类型 -->
                            <div class="mb-3">
                                <label class="form-label">合同类型</label>
                                <select class="form-select" name="Contract">
                                    <option value="Month-to-month">月付</option>
                                    <option value="One year">年付</option>
                                    <option value="Two year">两年付</option>
                                </select>
                            </div>
                            
                            <!-- 互联网服务 -->
                            <div class="mb-3">
                                <label class="form-label">互联网服务</label>
                                <select class="form-select" name="InternetService">
                                    <option value="Fiber optic">光纤</option>
                                    <option value="DSL">DSL</option>
                                    <option value="No">无</option>
                                </select>
                            </div>
                            
                            <!-- 其他服务复选框 -->
                            <h5 class="card-title mt-4">附加服务</h5>
                            <div class="row mb-3">
                                <div class="col-md-4">
                                    <div class="form-check">
                                        <input class="form-check-input" type="checkbox" name="OnlineSecurity" value="Yes" id="onlineSecurity">
                                        <label class="form-check-label" for="onlineSecurity">在线安全</label>
                                    </div>
                                </div>
                                <div class="col-md-4">
                                    <div class="form-check">
                                        <input class="form-check-input" type="checkbox" name="TechSupport" value="Yes" id="techSupport">
                                        <label class="form-check-label" for="techSupport">技术支持</label>
                                    </div>
                                </div>
                                <div class="col-md-4">
                                    <div class="form-check">
                                        <input class="form-check-input" type="checkbox" name="StreamingTV" value="Yes" id="streamingTV">
                                        <label class="form-check-label" for="streamingTV">流媒体电视</label>
                                    </div>
                                </div>
                            </div>
                            
                            <button type="submit" class="btn btn-primary w-100">预测流失风险</button>
                        </form>
                        
                        <!-- 结果显示 -->
                        <div id="result" class="mt-4" style="display: none;">
                            <h5>预测结果</h5>
                            <div id="resultContent" class="p-3 rounded"></div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <script src="https://code.jquery.com/jquery-3.6.0.min.js"></script>
    <script>
        $('#predictForm').on('submit', function(e) {
            e.preventDefault();
            
            const formData = {};
            $(this).find('input, select').each(function() {
                if (this.type === 'checkbox') {
                    formData[this.name] = this.checked ? 'Yes' : 'No';
                } else {
                    formData[this.name] = this.value;
                }
            });
            
            $.ajax({
                url: '/predict',
                method: 'POST',
                contentType: 'application/json',
                data: JSON.stringify(formData),
                success: function(response) {
                    $('#result').show();
                    const riskClass = 'result-' + response.risk_level;
                    const riskText = response.risk_level === 'high' ? '高风险' : 
                                    response.risk_level === 'medium' ? '中风险' : '低风险';
                    const churnText = response.churn_prediction === 1 ? '会流失' : '不会流失';
                    
                    $('#resultContent').attr('class', 'p-3 rounded ' + riskClass);
                    $('#resultContent').html(`
                        <p class="mb-1"><strong>预测:</strong> ${churnText}</p>
                        <p class="mb-1"><strong>流失概率:</strong> ${(response.churn_probability * 100).toFixed(2)}%</p>
                        <p class="mb-0"><strong>风险等级:</strong> ${riskText}</p>
                    `);
                },
                error: function(xhr) {
                    alert('预测失败: ' + xhr.responseJSON.error);
                }
            });
        });
    </script>
</body>
</html>
```

---

## 阶段7: 主运行脚本和测试

### Task 7.1: 主运行脚本

**Files:**
- Create: `src/run_pipeline.py`

**Step 1: 主逻辑**
```python
# src/run_pipeline.py
"""主运行脚本"""

import argparse
import logging
import sys
import os

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/pipeline.log'),
        logging.StreamHandler()
    ]
)

def run_preprocess():
    """运行预处理"""
    logging.info("开始数据预处理...")
    from src.preprocessing import DataPreprocessor
    import pandas as pd
    import joblib
    
    df = pd.read_csv('data/raw/telco_churn.csv')
    preprocessor = DataPreprocessor()
    X, y = preprocessor.fit_transform(df)
    
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    X_train_resampled, y_train_resampled = preprocessor.apply_smote(X_train, y_train)
    
    X_train_resampled.to_csv('data/processed/X_train.csv', index=False)
    X_test.to_csv('data/processed/X_test.csv', index=False)
    y_train_resampled.to_csv('data/processed/y_train.csv', index=False)
    y_test.to_csv('data/processed/y_test.csv', index=False)
    joblib.dump(preprocessor, 'models/preprocessor.pkl')
    
    logging.info("预处理完成")

def run_train():
    """运行训练"""
    logging.info("开始模型训练...")
    from src.train_baseline import train_models
    train_models()
    logging.info("训练完成")

def run_tune():
    """运行调优"""
    logging.info("开始超参数调优...")
    import pandas as pd
    import numpy as np
    from xgboost import XGBClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    import optuna
    import joblib
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    X_train = pd.read_csv('data/processed/X_train.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').iloc[:, 0]
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'random_state': 42,
            'use_label_encoder': False,
            'eval_metric': 'logloss'
        }
        model = XGBClassifier(**params)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
        return scores.mean()
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50)
    
    best_params = study.best_params
    best_params['random_state'] = 42
    best_params['use_label_encoder'] = False
    best_params['eval_metric'] = 'logloss'
    
    final_model = XGBClassifier(**best_params)
    final_model.fit(X_train, y_train)
    joblib.dump(final_model, 'models/best_xgboost_model.pkl')
    
    logging.info(f"最佳AUC: {study.best_value:.4f}")
    logging.info("调优完成")

def run_evaluate():
    """运行评估"""
    logging.info("开始模型评估...")
    from src.evaluate_model import evaluate
    evaluate()
    logging.info("评估完成")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['all', 'preprocess', 'train', 'tune', 'evaluate'],
                       default='all', help='运行阶段')
    args = parser.parse_args()
    
    os.makedirs('logs', exist_ok=True)
    
    if args.stage == 'all':
        run_preprocess()
        run_train()
        run_tune()
        run_evaluate()
    elif args.stage == 'preprocess':
        run_preprocess()
    elif args.stage == 'train':
        run_train()
    elif args.stage == 'tune':
        run_tune()
    elif args.stage == 'evaluate':
        run_evaluate()
```

### Task 7.2: 单元测试

**Files:**
- Create: `tests/test_preprocessing.py`
- Create: `tests/test_model.py`
- Create: `tests/test_api.py`

**Step 1: 预处理测试**
```python
# tests/test_preprocessing.py
"""预处理模块测试"""

import pytest
import pandas as pd
import numpy as np
import sys
sys.path.insert(0, 'src')

from preprocessing import DataPreprocessor

def test_preprocessor_fit():
    """测试预处理器fit方法"""
    df = pd.DataFrame({
        'tenure': [1, 2, 3],
        'MonthlyCharges': [30, 40, 50],
        'TotalCharges': ['30', '40', '50'],
        'gender': ['Male', 'Female', 'Male'],
        'Churn': ['Yes', 'No', 'No']
    })
    
    preprocessor = DataPreprocessor()
    preprocessor.fit(df)
    
    assert len(preprocessor.numeric_cols) > 0
    assert len(preprocessor.categorical_cols) >= 0

def test_preprocessor_transform():
    """测试预处理器transform方法"""
    df = pd.DataFrame({
        'tenure': [1, 2, 3],
        'MonthlyCharges': [30, 40, 50],
        'TotalCharges': ['30', '40', '50'],
        'gender': ['Male', 'Female', 'Male'],
        'Churn': ['Yes', 'No', 'No']
    })
    
    preprocessor = DataPreprocessor()
    X, y = preprocessor.fit_transform(df)
    
    assert X.shape[0] == 3
    assert len(y) == 3

def test_smote():
    """测试SMOTE过采样"""
    X = pd.DataFrame({'a': [1, 2, 3, 4, 5, 6], 'b': [6, 5, 4, 3, 2, 1]})
    y = pd.Series([0, 0, 0, 1, 1, 1])
    
    preprocessor = DataPreprocessor()
    X_res, y_res = preprocessor.apply_smote(X, y)
    
    assert len(X_res) >= len(X)
```

**Step 2: 模型测试**
```python
# tests/test_model.py
"""模型测试"""

import pytest
import pandas as pd
import numpy as np
import joblib
import os

def test_model_exists():
    """测试模型文件存在"""
    assert os.path.exists('models/best_xgboost_model.pkl'), "模型文件不存在"

def test_model_predict():
    """测试模型预测"""
    if not os.path.exists('models/best_xgboost_model.pkl'):
        pytest.skip("模型文件不存在")
    
    model = joblib.load('models/best_xgboost_model.pkl')
    X = pd.read_csv('data/processed/X_test.csv')
    
    y_pred = model.predict(X)
    
    assert len(y_pred) == len(X)
    assert all(p in [0, 1] for p in y_pred)
```

**Step 3: API测试**
```python
# tests/test_api.py
"""API测试"""

import pytest
import requests

BASE_URL = 'http://localhost:5000'

def test_predict_endpoint():
    """测试预测接口"""
    data = {
        'tenure': 12,
        'MonthlyCharges': 70,
        'Contract': 'Month-to-month',
        'InternetService': 'Fiber optic'
    }
    
    response = requests.post(f'{BASE_URL}/predict', json=data)
    
    assert response.status_code == 200
    result = response.json()
    assert 'churn_prediction' in result
    assert 'churn_probability' in result
    assert 'risk_level' in result
```

---

## 验收标准

### 验收清单

- [ ] 项目目录结构完整
- [ ] requirements.txt包含所有依赖
- [ ] 数据探索notebook可执行并生成图表
- [ ] 预处理类功能完整（fit/transform/SMOTE）
- [ ] 基线模型训练脚本可运行
- [ ] XGBoost调优脚本可运行
- [ ] 模型评估生成分类报告和SHAP图
- [ ] Flask API可启动并响应预测请求
- [ ] Web前端页面可正常显示和交互
- [ ] 主运行脚本支持--stage参数
- [ ] 单元测试可执行
- [ ] README.md文档完整
