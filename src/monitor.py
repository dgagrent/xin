# -*- coding: utf-8 -*-
"""
模型监控模块

功能：
- 定期评估模型性能
- 检测模型性能下降
- 触发模型重训练流程
- 记录监控日志
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
import time
from datetime import datetime, timedelta
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import logging


class ModelMonitor:
    """模型监控类"""
    
    def __init__(self, model_path='models/best_xgboost_model.pkl', 
                 preprocessor_path='models/preprocessor.pkl',
                 data_path='data/raw/telco_churn.csv',
                 threshold=0.05):
        """
        初始化监控器
        
        Parameters:
        -----------
        model_path : str - 模型文件路径
        preprocessor_path : str - 预处理器文件路径
        data_path : str - 原始数据路径
        threshold : float - 性能下降阈值
        """
        self.model_path = model_path
        self.preprocessor_path = preprocessor_path
        self.data_path = data_path
        self.threshold = threshold
        self.baseline_metrics = None
        self.history = []
        
        # 设置日志
        self._setup_logging()
    
    def _setup_logging(self):
        """设置日志"""
        os.makedirs('logs', exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('logs/monitor.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def load_model(self):
        """加载模型和预处理器"""
        self.model = joblib.load(self.model_path)
        self.preprocessor = joblib.load(self.preprocessor_path)
        self.logger.info("模型加载成功")
    
    def set_baseline(self, metrics):
        """
        设置基线指标
        
        Parameters:
        -----------
        metrics : dict - 基线性能指标
        """
        self.baseline_metrics = metrics
        self.logger.info(f"基线指标已设置: {metrics}")
    
    def evaluate_current_model(self, X_test, y_test):
        """
        评估当前模型
        
        Parameters:
        -----------
        X_test : DataFrame - 测试特征
        y_test : Series - 测试标签
        
        Returns:
        --------
        metrics : dict - 当前模型指标
        """
        if not hasattr(self, 'model'):
            self.load_model()
        
        y_pred = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred),
            'auc_roc': roc_auc_score(y_test, y_proba),
            'timestamp': datetime.now().isoformat()
        }
        
        return metrics
    
    def check_performance(self, current_metrics):
        """
        检查性能是否下降
        
        Parameters:
        -----------
        current_metrics : dict - 当前模型指标
        
        Returns:
        --------
        result : dict - 检查结果
        """
        if self.baseline_metrics is None:
            self.logger.warning("未设置基线指标，跳过性能检查")
            return {'status': 'no_baseline', 'needs_retrain': False}
        
        # 计算性能下降
        auc_drop = self.baseline_metrics['auc_roc'] - current_metrics['auc_roc']
        f1_drop = self.baseline_metrics['f1'] - current_metrics['f1']
        
        needs_retrain = auc_drop > self.threshold or f1_drop > self.threshold
        
        result = {
            'status': 'degraded' if needs_retrain else 'healthy',
            'needs_retrain': needs_retrain,
            'auc_drop': auc_drop,
            'f1_drop': f1_drop,
            'baseline_auc': self.baseline_metrics['auc_roc'],
            'current_auc': current_metrics['auc_roc'],
            'baseline_f1': self.baseline_metrics['f1'],
            'current_f1': current_metrics['f1']
        }
        
        if needs_retrain:
            self.logger.warning(f"模型性能下降! AUC下降: {auc_drop:.4f}, F1下降: {f1_drop:.4f}")
        else:
            self.logger.info(f"模型性能正常. AUC: {current_metrics['auc_roc']:.4f}")
        
        return result
    
    def run_monitoring(self, test_data_path='data/processed/X_test.csv'):
        """
        运行监控流程
        
        Parameters:
        -----------
        test_data_path : str - 测试数据路径
        
        Returns:
        --------
        result : dict - 监控结果
        """
        # 加载模型和预处理器
        self.load_model()
        
        
        try:
            df = pd.read_csv(self.data_path)
            df = self.preprocessor.create_features(df)
            X, y = self.preprocessor.fit_transform(df)
            _, X_test_monitor, _, y_test_monitor = self.preprocessor.split_data(
                X, y, test_size=0.3, random_state=42
            )
            
            # 评估当前模型
            current_metrics = self.evaluate_current_model(X_test_monitor, y_test_monitor)
            self.logger.info(f"当前模型指标: {current_metrics}")
            
            # 检查性能
            result = self.check_performance(current_metrics)
            
            # 记录历史
            self.history.append({
                'timestamp': datetime.now().isoformat(),
                'metrics': current_metrics,
                'check_result': result
            })
            
            # 保存监控历史
            self._save_history()
            
            return result
            
        except Exception as e:
            self.logger.error(f"监控失败: {str(e)}")
            return {'status': 'error', 'error': str(e)}
    
    def _save_history(self):
        """保存监控历史"""
        os.makedirs('results', exist_ok=True)
        history_file = 'results/monitoring_history.json'
        
        with open(history_file, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"监控历史已保存到: {history_file}")
    
    def trigger_retrain(self):
        """
        触发模型重训练
        
        Returns:
        --------
        success : bool - 是否成功触发重训练
        """
        self.logger.info("触发模型重训练流程...")
        
        try:
            # 导入训练模块
            from src.preprocessing import run_preprocessing as preprocess
            from src.train_baseline import train_models
            from src.tune_xgboost import run_tuning
            
            # 重新预处理数据
            self.logger.info("步骤1: 重新预处理数据...")
            preprocess()
            
            # 重新训练模型
            self.logger.info("步骤2: 重新训练模型...")
            train_models()
            
            # 重新调优
            self.logger.info("步骤3: 重新调优超参数...")
            run_tuning()
            
            # 重新加载新模型
            self.load_model()
            
            # 更新基线
            X_test = pd.read_csv('data/processed/X_test.csv')
            y_test = pd.read_csv('data/processed/y_test.csv').iloc[:, 0]
            new_metrics = self.evaluate_current_model(X_test, y_test)
            self.set_baseline(new_metrics)
            
            self.logger.info("模型重训练完成!")
            return True
            
        except Exception as e:
            self.logger.error(f"重训练失败: {str(e)}")
            return False
    
    def schedule_monitoring(self, interval_hours=24):
        """
        定时监控
        
        Parameters:
        -----------
        interval_hours : int - 监控间隔（小时）
        """
        self.logger.info(f"开始定时监控，间隔: {interval_hours}小时")
        
        while True:
            result = self.run_monitoring()
            
            if result.get('needs_retrain'):
                self.logger.warning("检测到性能下降，触发重训练...")
                self.trigger_retrain()
            
            # 等待下一个周期
            self.logger.info(f"等待 {interval_hours} 小时后进行下一次监控...")
            time.sleep(interval_hours * 3600)


def quick_monitor():
    """快速监控函数"""
    monitor = ModelMonitor()
    
    # 设置基线（从之前的评估结果）
    monitor.set_baseline({
        'accuracy': 0.77,
        'precision': 0.57,
        'recall': 0.60,
        'f1': 0.58,
        'auc_roc': 0.84
    })
    
    # 运行监控
    result = monitor.run_monitoring()
    
    print("\n" + "="*50)
    print("监控结果:")
    print("="*50)
    for key, value in result.items():
        print(f"  {key}: {value}")
    
    if result.get('needs_retrain'):
        print("\n建议: 触发模型重训练")
    else:
        print("\n状态: 模型性能正常")
    
    return result


if __name__ == '__main__':
    quick_monitor()
