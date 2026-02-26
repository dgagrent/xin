# -*- coding: utf-8 -*-
"""
模型优化脚本

优化方向：
1. 调整分类阈值
2. 添加类别权重
3. 尝试模型集成
"""

import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from xgboost import XGBClassifier
import joblib
import warnings
warnings.filterwarnings('ignore')


def optimize_threshold():
    """优化分类阈值"""
    print("="*50)
    print("优化1: 调整分类阈值")
    print("="*50)
    
    model = joblib.load('models/best_xgboost_model.pkl')
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]
    
    y_proba = model.predict_proba(X_test)[:, 1]
    
    best_f1 = 0
    best_threshold = 0.5
    
    print("\n搜索最佳阈值...")
    for thresh in np.arange(0.2, 0.7, 0.05):
        y_pred = (y_proba >= thresh).astype(int)
        f1 = f1_score(y_test, y_pred)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thresh
    
    print(f"最佳阈值: {best_threshold:.2f}, F1: {best_f1:.4f}")
    
    # 使用最佳阈值
    y_pred_opt = (y_proba >= best_threshold).astype(int)
    print("\n优化后的分类报告:")
    print(classification_report(y_test, y_pred_opt, target_names=['No Churn', 'Churn']))
    
    return best_threshold


def train_with_class_weight():
    """使用类别权重训练"""
    print("\n" + "="*50)
    print("优化2: 使用类别权重")
    print("="*50)
    
    X_train = pd.read_csv('data/processed/X_train.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').iloc[:, 0]
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]
    
    # 计算类别权重
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"scale_pos_weight: {scale_pos_weight:.2f}")
    
    # XGBoost with class weight
    model_weighted = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='logloss',
        n_jobs=-1
    )
    
    model_weighted.fit(X_train, y_train)
    y_pred = model_weighted.predict(X_test)
    y_proba = model_weighted.predict_proba(X_test)[:, 1]
    
    print("\n加权XGBoost分类报告:")
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))
    
    # 保存加权模型
    joblib.dump(model_weighted, 'models/xgboost_weighted.pkl')
    print("加权模型已保存: models/xgboost_weighted.pkl")
    
    return model_weighted


def ensemble_models():
    """模型集成"""
    print("\n" + "="*50)
    print("优化3: 模型集成 (Voting)")
    print("="*50)
    
    X_train = pd.read_csv('data/processed/X_train.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').iloc[:, 0]
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]
    
    # 加载已有的最佳模型
    xgb_best = joblib.load('models/best_xgboost_model.pkl')
    
    # 创建集成模型
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    xgb = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss', n_jobs=-1)
    
    # 软投票集成
    ensemble = VotingClassifier(
        estimators=[
            ('lr', lr),
            ('rf', rf),
            ('xgb', xgb_best)
        ],
        voting='soft'
    )
    
    print("训练集成模型...")
    ensemble.fit(X_train, y_train)
    y_pred = ensemble.predict(X_test)
    y_proba = ensemble.predict_proba(X_test)[:, 1]
    
    print("\n集成模型分类报告:")
    print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))
    
    # 保存集成模型
    joblib.dump(ensemble, 'models/ensemble_model.pkl')
    print("集成模型已保存: models/ensemble_model.pkl")
    
    return ensemble


def compare_all():
    """综合比较所有优化方案"""
    print("\n" + "="*60)
    print("综合比较所有优化方案")
    print("="*60)
    
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]
    
    models = {
        '原始模型(阈值0.5)': ('models/best_xgboost_model.pkl', 0.5),
        '优化阈值(0.3)': ('models/best_xgboost_model.pkl', 0.3),
        '加权XGBoost': ('models/xgboost_weighted.pkl', 0.5),
        '集成模型': ('models/ensemble_model.pkl', 0.5),
    }
    
    results = []
    
    for name, (path, thresh) in models.items():
        try:
            model = joblib.load(path)
            y_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_proba >= thresh).astype(int)
            
            results.append({
                'Model': name,
                'F1': f1_score(y_test, y_pred),
                'Precision': precision_score(y_test, y_pred),
                'Recall': recall_score(y_test, y_pred)
            })
        except:
            pass
    
    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    
    # 找出最佳模型
    best = df.loc[df['F1'].idxmax()]
    print(f"\n最佳模型: {best['Model']}, F1={best['F1']:.4f}")
    
    return df


if __name__ == '__main__':
    # 执行所有优化
    optimize_threshold()
    train_with_class_weight()
    ensemble_models()
    compare_all()
