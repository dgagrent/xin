# 电信客户流失预测系统

使用机器学习预测电信客户流失的系统。

## 项目结构

```
telco-churn-prediction/
├── data/                  # 数据目录
│   ├── raw/              # 原始数据
│   └── processed/        # 预处理后的数据
├── src/                  # 源代码
│   ├── preprocessing.py  # 数据预处理
│   ├── train_baseline.py # 基线模型训练
│   ├── tune_xgboost.py  # XGBoost超参数调优
│   ├── evaluate_model.py # 模型评估
│   ├── run_pipeline.py  # 主运行脚本
│   └── monitor.py       # 模型监控
├── notebooks/            # Jupyter Notebook
│   └── 01_data_exploration.ipynb
├── models/               # 保存的模型
├── app/                  # Flask Web应用
│   ├── app.py            # Flask应用
│   ├── templates/        # HTML模板
│   └── test_api.py       # API测试
├── tests/                # 单元测试
├── results/              # 结果输出
│   └── figures/          # 可视化图表
├── config/               # 配置文件
├── logs/                 # 日志文件
├── requirements.txt      # 依赖包
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行完整管道

```bash
python src/run_pipeline.py --stage all
```

### 3. 单独运行各阶段

```bash
# 数据预处理
python src/run_pipeline.py --stage preprocess

# 训练模型
python src/run_pipeline.py --stage train

# 超参数调优
python src/run_pipeline.py --stage tune

# 评估模型
python src/run_pipeline.py --stage evaluate
```

### 4. 启动Web服务

```bash
python app/app.py
```

访问 http://localhost:5000 使用预测界面。

## 功能特性

### 数据分析
- 探索性数据分析 (EDA)
- 可视化：流失分布、数值特征分布、相关性热力图、箱线图、分类特征堆积柱状图

### 数据处理
- 缺失值处理（中位数/众数）
- 独热编码
- 特征标准化
- 特征工程（TenureGroup, AvgMonthlyCharge, NumServices）
- SMOTE过采样处理类别不平衡

### 模型训练
- 多模型对比（逻辑回归、随机森林、XGBoost）
- Optuna超参数优化（50次试验）
- 5折分层交叉验证

### 模型评估
- 分类报告和混淆矩阵
- 特征重要性分析
- SHAP可解释性分析

### Web应用
- RESTful API (/predict)
- Bootstrap 5前端界面
- 实时预测和风险评估

### 模型监控 (新增)
- 性能监控 `python src/monitor.py`
- 自动检测性能下降
- 触发模型重训练

## API使用

### 预测接口

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 12,
    "MonthlyCharges": 70,
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic"
  }'
```

响应示例:
```json
{
  "churn_prediction": 0,
  "churn_probability": 0.0356,
  "risk_level": "low"
}
```

## 依赖

- Python 3.9-3.11
- pandas, scikit-learn, xgboost
- imbalanced-learn, optuna, shap
- flask, matplotlib, seaborn

## 项目阶段

| 阶段 | 命令 | 说明 |
|------|------|------|
| 预处理 | `--stage preprocess` | 数据清洗、特征工程、SMOTE |
| 训练 | `--stage train` | 基线模型对比 |
| 调优 | `--stage tune` | XGBoost超参数优化 |
| 评估 | `--stage evaluate` | 模型评估、SHAP分析 |
| 完整 | `--stage all` | 执行所有阶段 |

## 测试

```bash
# 运行所有测试
pytest tests/ -v

# 运行单个测试
pytest tests/test_preprocessing.py -v
pytest tests/test_model.py -v
pytest tests/test_api.py -v
```

## 监控

```bash
# 快速监控
python src/monitor.py
```

## 输出文件

- `results/baseline_metrics.csv` - 基线模型评估指标
- `results/tuning_history.csv` - 超参数调优历史
- `results/classification_report.txt` - 分类报告
- `results/shap_values.pkl` - SHAP值
- `results/figures/` - 可视化图表
  - `churn_distribution.png` - 流失分布饼图
  - `numeric_distribution.png` - 数值特征分布
  - `correlation_heatmap.png` - 相关性热力图
  - `monthly_charges_boxplot.png` - 月费用箱线图
  - `categorical_churn_stacked.png` - 分类特征堆积柱状图
  - `roc_curves.png` - ROC曲线对比
  - `feature_importance.png` - 特征重要性
  - `shap_summary.png` - SHAP摘要图
