# -*- coding: utf-8 -*-
"""
主运行脚本

整合整个项目流程，支持按阶段运行：
- all: 完整管道
- preprocess: 数据预处理
- train: 训练模型
- tune: 超参数调优
- evaluate: 模型评估
"""

import argparse
import logging
import sys
import os


def setup_logging():
    """配置日志"""
    os.makedirs('logs', exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/pipeline.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )


def run_preprocess():
    """运行数据预处理"""
    logging.info("=" * 50)
    logging.info("开始数据预处理...")
    logging.info("=" * 50)
    
    from src.preprocessing import DataPreprocessor
    import pandas as pd
    import joblib
    
    # 加载数据
    df = pd.read_csv('data/raw/telco_churn.csv')
    logging.info(f"原始数据形状: {df.shape}")
    
    # 创建预处理器
    preprocessor = DataPreprocessor()
    
    # 创建特征
    df = preprocessor.create_features(df)
    
    # 拟合并转换
    X, y = preprocessor.fit_transform(df)
    logging.info(f"预处理后特征形状: {X.shape}")
    
    # 拆分数据集
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y, test_size=0.3)
    logging.info(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
    
    # 应用SMOTE
    X_train_resampled, y_train_resampled = preprocessor.apply_smote(X_train, y_train)
    logging.info(f"SMOTE后训练集: {X_train_resampled.shape}")
    
    # 保存数据
    os.makedirs('data/processed', exist_ok=True)
    X_train_resampled.to_csv('data/processed/X_train.csv', index=False)
    X_test.to_csv('data/processed/X_test.csv', index=False)
    y_train_resampled.to_csv('data/processed/y_train.csv', index=False)
    y_test.to_csv('data/processed/y_test.csv', index=False)
    
    # 保存预处理器
    os.makedirs('models', exist_ok=True)
    preprocessor.save('models/preprocessor.pkl')
    
    logging.info("数据预处理完成!")


def run_train():
    """运行基线模型训练"""
    logging.info("=" * 50)
    logging.info("开始基线模型训练...")
    logging.info("=" * 50)
    
    from src.train_baseline import train_models
    results = train_models()
    
    logging.info("基线模型训练完成!")
    return results


def run_tune():
    """运行超参数调优"""
    logging.info("=" * 50)
    logging.info("开始XGBoost超参数调优...")
    logging.info("=" * 50)
    
    import pandas as pd
    import numpy as np
    from xgboost import XGBClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    import optuna
    import joblib
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    # 加载数据
    X_train = pd.read_csv('data/processed/X_train.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').iloc[:, 0]
    
    logging.info(f"训练数据形状: {X_train.shape}")
    
    # 定义目标函数
    def objective(trial):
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
    
    # 运行优化
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=50, show_progress_bar=False)
    
    logging.info(f"最佳AUC: {study.best_value:.4f}")
    logging.info(f"最佳参数: {study.best_params}")
    
    # 训练最终模型
    best_params = study.best_params.copy()
    best_params['random_state'] = 42
    best_params['use_label_encoder'] = False
    best_params['eval_metric'] = 'logloss'
    best_params['n_jobs'] = -1
    
    final_model = XGBClassifier(**best_params)
    final_model.fit(X_train, y_train)
    
    # 保存模型
    joblib.dump(final_model, 'models/best_xgboost_model.pkl')
    
    # 保存调优历史
    history_df = pd.DataFrame([
        {'trial': t.number, 'value': t.value, **t.params}
        for t in study.trials
    ])
    os.makedirs('results', exist_ok=True)
    history_df.to_csv('results/tuning_history.csv', index=False)
    
    logging.info("超参数调优完成!")
    logging.info(f"模型已保存到 models/best_xgboost_model.pkl")


def run_evaluate():
    """运行模型评估"""
    logging.info("=" * 50)
    logging.info("开始模型评估...")
    logging.info("=" * 50)
    
    from src.evaluate_model import evaluate
    evaluate()
    
    logging.info("模型评估完成!")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='电信客户流失预测系统')
    parser.add_argument(
        '--stage', 
        choices=['all', 'preprocess', 'train', 'tune', 'evaluate'],
        default='all',
        help='运行阶段: all(完整管道), preprocess(预处理), train(训练), tune(调优), evaluate(评估)'
    )
    args = parser.parse_args()
    
    # 配置日志
    setup_logging()
    
    logging.info(f"开始执行阶段: {args.stage}")
    logging.info("=" * 50)
    
    try:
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
        
        logging.info("=" * 50)
        logging.info("执行完成!")
        logging.info("=" * 50)
        
    except Exception as e:
        logging.error(f"执行失败: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
