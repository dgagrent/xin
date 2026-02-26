# -*- coding: utf-8 -*-
"""
基线模型训练脚本

训练和比较三个基线模型：
- 逻辑回归 (Logistic Regression)
- 随机森林 (Random Forest)
- XGBoost

评估指标：准确率、精确率、召回率、F1分数、AUC-ROC
"""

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


def train_models():
    """
    训练并评估基线模型
    """
    # 加载预处理后的数据
    print("正在加载预处理后的数据...")
    X_train = pd.read_csv('data/processed/X_train.csv')
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').iloc[:, 0]
    y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]
    
    print(f"训练集形状: {X_train.shape}")
    print(f"测试集形状: {X_test.shape}")
    
    # 定义模型
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, 
            random_state=42,
            solver='lbfgs'
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100, 
            random_state=42,
            n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=100, 
            random_state=42, 
            use_label_encoder=False, 
            eval_metric='logloss',
            n_jobs=-1
        )
    }
    
    # 训练和评估
    results = {}
    print("\n" + "="*60)
    
    for name, model in models.items():
        print(f"\n正在训练 {name}...")
        
        # 训练模型
        model.fit(X_train, y_train)
        
        # 预测
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # 计算指标
        results[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'auc_roc': roc_auc_score(y_test, y_proba),
            'model': model,
            'y_proba': y_proba,
            'y_pred': y_pred
        }
        
        print(f"  Accuracy:  {results[name]['accuracy']:.4f}")
        print(f"  Precision: {results[name]['precision']:.4f}")
        print(f"  Recall:    {results[name]['recall']:.4f}")
        print(f"  F1 Score: {results[name]['f1']:.4f}")
        print(f"  AUC-ROC:  {results[name]['auc_roc']:.4f}")
    
    # 绘制ROC曲线
    print("\n正在绘制ROC曲线...")
    plt.figure(figsize=(10, 8))
    
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    for i, (name, result) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(y_test, result['y_proba'])
        plt.plot(
            fpr, tpr, 
            label=f"{name} (AUC={result['auc_roc']:.4f})",
            color=colors[i],
            linewidth=2
        )
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Guess')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    os.makedirs('results/figures', exist_ok=True)
    plt.savefig('results/figures/roc_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("ROC曲线已保存: results/figures/roc_curves.png")
    
    # 保存评估指标到CSV
    print("\n正在保存评估指标...")
    metrics_df = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': [r['accuracy'] for r in results.values()],
        'Precision': [r['precision'] for r in results.values()],
        'Recall': [r['recall'] for r in results.values()],
        'F1': [r['f1'] for r in results.values()],
        'AUC-ROC': [r['auc_roc'] for r in results.values()]
    })
    os.makedirs('results', exist_ok=True)
    metrics_df.to_csv('results/baseline_metrics.csv', index=False)
    print("评估指标已保存: results/baseline_metrics.csv")
    
    # 保存最佳模型
    best_model_name = max(results, key=lambda x: results[x]['auc_roc'])
    print(f"\n最佳模型: {best_model_name} (AUC-ROC: {results[best_model_name]['auc_roc']:.4f})")
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(results[best_model_name]['model'], 'models/baseline_model.pkl')
    print("最佳模型已保存: models/baseline_model.pkl")
    
    print("\n" + "="*60)
    print("基线模型训练完成!")
    
    return results


if __name__ == '__main__':
    train_models()
