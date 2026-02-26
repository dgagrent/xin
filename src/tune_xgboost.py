# -*- coding: utf-8 -*-
"""
XGBoost超参数调优脚本

使用Optuna进行超参数优化
"""

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
import optuna
import joblib
import os

# 禁用Optuna日志
optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(trial, X_train, y_train):
    """目标函数"""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'random_state': 42,
        'use_label_encoder': False,
        'eval_metric': 'logloss',
        'n_jobs': -1
    }
    
    model = XGBClassifier(**params)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
    
    return scores.mean()


def run_tuning():
    """运行超参数调优"""
    print("=" * 50)
    print("XGBoost超参数调优")
    print("=" * 50)
    
    # 加载数据
    print("\n正在加载数据...")
    X_train = pd.read_csv('data/processed/X_train.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').iloc[:, 0]
    
    print(f"训练数据形状: {X_train.shape}")
    print(f"流失率: {y_train.mean()*100:.2f}%")
    
    # 创建学习器
    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction='maximize', sampler=sampler)
    
    # 运行优化
    print("\n正在运行50次试验...")
    study.optimize(
        lambda trial: objective(trial, X_train, y_train),
        n_trials=50,
        show_progress_bar=False
    )
    
    # 输出结果
    print(f"\n最佳AUC: {study.best_value:.4f}")
    print(f"最佳参数:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    
    # 训练最终模型
    print("\n正在训练最终模型...")
    best_params = study.best_params.copy()
    best_params['random_state'] = 42
    best_params['use_label_encoder'] = False
    best_params['eval_metric'] = 'logloss'
    best_params['n_jobs'] = -1
    
    final_model = XGBClassifier(**best_params)
    final_model.fit(X_train, y_train)
    
    # 保存模型
    os.makedirs('models', exist_ok=True)
    joblib.dump(final_model, 'models/best_xgboost_model.pkl')
    print(f"模型已保存到: models/best_xgboost_model.pkl")
    
    # 保存调优历史
    os.makedirs('results', exist_ok=True)
    history_df = pd.DataFrame([
        {'trial': t.number, 'value': t.value, **t.params}
        for t in study.trials
    ])
    history_df.to_csv('results/tuning_history.csv', index=False)
    print(f"调优历史已保存到: results/tuning_history.csv")
    
    print("\n" + "=" * 50)
    print("超参数调优完成!")
    print("=" * 50)
    
    return study


if __name__ == '__main__':
    run_tuning()
