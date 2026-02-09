# MLOps Project - Customer Churn Prediction

Dự án mẫu demonstrating một ML pipeline chuẩn production-ready với **XGBoost** và **MLflow**.

## 📋 Tóm tắt

Mock dự án cho buổi phỏng vấn MLOps tại Ubisoft. Demonstrates:

- **Data Version Control** với DVC
- **Experiment Tracking** với MLflow
- **XGBoost** model với hyperparameter tuning
- **Feature Engineering** pipeline
- **Model Registry** cho production deployment

## 🏗️ Cấu trúc dự án

```
test-cookie/
├── data/
│   ├── raw/              # Dữ liệu thô (tracked by DVC)
│   │   ├── train.csv
│   │   └── test.csv
│   └── processed/        # Dữ liệu đã xử lý
│       └── features/     # Feature engineering outputs
│           ├── train_features.csv
│           ├── train_target.csv
│           ├── test_features.csv
│           ├── test_target.csv
│           └── scaler.pkl
├── models/               # Trained models (tracked by DVC)
│   └── xgboost_model.json
├── test_cookie/
│   ├── config.py         # Configuration & paths
│   ├── dataset.py        # Data preprocessing
│   ├── features.py       # Feature engineering
│   └── modeling/
│       ├── train.py      # Model training + MLflow
│       ├── predict.py    # Inference
│       └── evaluate.py   # Model evaluation
├── dvc.yaml              # DVC pipeline definition
├── params.yaml           # Hyperparameters
└── mlruns/               # MLflow experiments
```

## 🚀 Quick Start

### 1. Generate mock data
```bash
uv run python scripts/generate_mock_data.py
```

### 2. Run full pipeline manually
```bash
# Step 1: Data preprocessing
uv run python -m test_cookie.dataset

# Step 2: Feature engineering
uv run python -m test_cookie.features

# Step 3: Train model
uv run python -m test_cookie.modeling.train

# Step 4: Inference
uv run python test_cookie/modeling/predict.py main
```

### 3. Run with DVC pipeline
```bash
# Initialize DVC (first time only)
dvc init

# Run entire pipeline
dvc repro

# Pull data from remote
dvc pull

# Push data to remote
dvc push
```

## 📊 MLflow Tracking

```bash
# Start MLflow UI
mlflow ui

# View at http://localhost:5000
```

**MLflow logs:**
- Parameters: `n_estimators`, `max_depth`, `learning_rate`, ...
- Metrics: `accuracy`, `precision`, `recall`, `f1_score`, `auc`
- Artifacts: Model file, confusion matrix, ROC curves
- Model: Registered as `churn_predictor`

## 🔧 Hyperparameters

File [params.yaml](params.yaml) định nghĩa:

```yaml
model:
  n_estimators: 100
  max_depth: 6
  learning_rate: 0.1
  scale_pos_weight: "auto"  # Auto-calculate for imbalanced data
```

## 📈 Model Results

| Metric | Train | Test |
|--------|-------|------|
| Accuracy | 87.88% | 74.29% |
| F1 Score | - | 0.19 |
| AUC | - | 0.60 |

> **Note**: F1 thấp do class imbalance (11.9% churn rate). Trong production:
> - Sử dụng SMOTE hoặc class weights
> - Tụyl chỉnh threshold để optimize recall/precision tradeoff
> - Collect more data cho minority class

## 🎯 Key MLOps Concepts Demonstrated

### 1. **Data Version Control (DVC)**
- `.dvc` files track data versions (như Git cho code)
- `dvc.yaml` định nghĩa pipeline stages
- `dvc.lock` cache outputs để tránh recomputation

### 2. **Experiment Tracking (MLflow)**
- Mỗi run có unique ID
- So sánh experiments qua UI
- Model Registry để quản lý versions (Staging → Production)

### 3. **Reproducibility**
- `params.yaml` version hyperparameters
- `scaler.pkl` lưu preprocessing state
- `random_state` đảm bảo consistency

### 4. **Modular Design**
- Separation of concerns: data → features → train → predict
- Mỗi module có CLI riêng với typer
- Dễ test và maintain

## 💡 Interview Talking Points

### **DVC vs MLflow**
- **DVC**: Quản lý data versions + pipeline orchestration
- **MLflow**: Experiment tracking + Model Registry
- **Combined**: DVC track input data, MLflow track outputs

### **XGBoost vs Random Forest**
|  | XGBoost | Random Forest |
|--|---------|---------------|
| Algorithm | Gradient Boosting | Bagging |
| Strength | High accuracy | Stable, less overfitting |
| Use case | Competitions, production | Baseline, quick prototyping |

### **Production Considerations**
1. **Class Imbalance**: `scale_pos_weight` calculated automatically
2. **Feature Scaling**: StandardScaler fit on train only
3. **Model Serialization**: XGBoost `.json` format (not pickle!)
4. **Monitoring**: Track data drift, model decay

## 🔮 Next Steps for Production

- [ ] Setup CI/CD với GitHub Actions
- [ ] Add automated testing (pytest)
- [ ] Containerize với Docker
- [ ] Deploy MLflow tracking server
- [ ] Setup DVC remote storage (S3/GCS)
- [ ] Add model monitoring (Evidently AI)
- [ ] Implement A/B testing framework

## 📚 References

- [DVC Documentation](https://dvc.org/doc)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [XGBoost Parameters](https://xgboost.readthedocs.io/en/latest/parameter.html)
- [Cookiecutter Data Science](https://drivendata.github.io/cookiecutter-data-science/)

---

**Generated for Ubisoft MLOps Interview Preparation**
