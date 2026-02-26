# -*- coding: utf-8 -*-
"""
模型评估与SHAP解释脚本
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import shap
import os


def evaluate():
    """评估模型并生成SHAP解释"""
    print("=" * 50)
    print("模型评估与SHAP解释")
    print("=" * 50)
    
    # 加载模型和数据
    print("\n正在加载模型和数据...")
    model = joblib.load('models/best_xgboost_model.pkl')
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]
    
    print(f"测试集形状: {X_test.shape}")
    
    # 预测
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # 生成分类报告
    report = classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'])
    print("\n分类报告:")
    print(report)
    
    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    print("\n混淆矩阵:")
    print(cm)
    
    # 保存分类报告
    os.makedirs('results', exist_ok=True)
    with open('results/classification_report.txt', 'w', encoding='utf-8') as f:
        f.write("=== 分类报告 ===\n\n")
        f.write(report)
        f.write("\n\n=== 混淆矩阵 ===\n\n")
        f.write(str(cm))
    print("\n分类报告已保存到: results/classification_report.txt")
    
    # 特征重要性
    print("\n正在计算特征重要性...")
    importance = pd.DataFrame({
        'feature': X_test.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # 绘制特征重要性
    os.makedirs('results/figures', exist_ok=True)
    plt.figure(figsize=(12, 8))
    top_20 = importance.head(20)
    plt.barh(range(len(top_20)), top_20['importance'].values)
    plt.yticks(range(len(top_20)), top_20['feature'].values)
    plt.xlabel('Feature Importance')
    plt.title('Top 20 Feature Importances (XGBoost)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('results/figures/feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("特征重要性图已保存到: results/figures/feature_importance.png")
    
    # SHAP分析
    print("\n正在计算SHAP值...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    # SHAP摘要图
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig('results/figures/shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("SHAP摘要图已保存到: results/figures/shap_summary.png")
    
    # SHAP依赖图（最重要的3个特征）
    top_features = importance['feature'].head(3).tolist()
    for feat in top_features:
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(feat, shap_values, X_test, show=False)
        plt.tight_layout()
        safe_name = feat.replace(' ', '_').replace('/', '_')
        plt.savefig(f'results/figures/shap_dependence_{safe_name}.png', dpi=150, bbox_inches='tight')
        plt.close()
    print("SHAP依赖图已保存到: results/figures/shap_dependence_*.png")
    
    # 保存SHAP值
    joblib.dump(shap_values, 'results/shap_values.pkl')
    print("SHAP值已保存到: results/shap_values.pkl")
    
    # 输出最重要的5个特征
    print("\n" + "=" * 50)
    print("最重要的5个特征:")
    print("=" * 50)
    for i, (_, row) in enumerate(importance.head(5).iterrows()):
        direction = "↑ 正向影响" if row['importance'] > 0 else "↓ 负向影响"
        print(f"  {i+1}. {row['feature']}: {row['importance']:.4f} ({direction})")
    
    print("\n" + "=" * 50)
    print("模型评估完成!")
    print("=" * 50)


if __name__ == '__main__':
    evaluate()
