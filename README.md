# Industrial AI – Predictive Maintenance & Anomaly Detection Platform
## 🚀 Live Demo

[Open Industrial AI Dashboard](https://industrial--ai.streamlit.app/)

An end-to-end machine learning project for industrial equipment failure prediction, anomaly detection and explainable AI.

## Project Overview

Unexpected equipment failures can cause production delays, maintenance costs and operational disruptions.

This project explores how machine learning can help identify potential equipment failures and unusual operating patterns using machine operating measurements.

The platform combines supervised machine learning, unsupervised anomaly detection and Explainable AI in an interactive Streamlit dashboard.

## Objectives

- Predict machine failures using operating measurements.
- Compare Random Forest and XGBoost classification models.
- Identify unusual machine operating patterns using Isolation Forest.
- Explain model predictions using SHAP.
- Present results through an interactive dashboard.

## Technologies Used

| Category         | Technologies          |
| ---------------- | --------------------- |
| Programming      | Python                |
| Data Processing  | Pandas, NumPy         |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI   | SHAP                  |
| Visualization    | Matplotlib, Plotly    |
| Dashboard        | Streamlit             |
| Model Storage    | Joblib                |

## Dataset

**UCI AI4I 2020 Predictive Maintenance Dataset**

The project uses the AI4I 2020 benchmark dataset containing 10,000 records of synthetic industrial machine operating data.

Features include:

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine type

The target variable is `Machine failure`.

The five failure-mode indicators were excluded from model inputs to prevent target leakage.

## Project Workflow

1. Data collection and exploratory data analysis.
2. Data cleaning and feature engineering.
3. Feature creation:
   - Temperature Difference
   - Mechanical Power
   - Tool Wear Category
4. Data leakage prevention.
5. Model training using Random Forest and XGBoost.
6. Model evaluation.
7. SHAP-based model explainability.
8. Isolation Forest anomaly detection.
9. Interactive Streamlit dashboard.

## Model Performance

Results from the held-out test set:

| Metric    | Random Forest | XGBoost |
| --------- | ------------: | ------: |
| Accuracy  |        99.05% |  98.25% |
| Precision |        91.53% |  69.88% |
| Recall    |        79.41% |  85.29% |
| F1 Score  |        85.04% |  76.82% |
| ROC-AUC   |        96.45% |  98.00% |
| PR-AUC    |        84.74% |  87.88% |

Random Forest achieved a higher F1 score and precision, while XGBoost achieved higher recall, ROC-AUC and PR-AUC.

## Anomaly Detection

Isolation Forest was implemented to identify unusual operating patterns.

An initial experiment used automatic contamination settings. A second experiment used a 5% contamination setting.

Results with the 5% setting:

- Total observations: 10,000
- Anomalies identified: 500
- Normal observations: 9,500
- Actual failure records flagged as anomalies: 117

Anomalies do not necessarily represent actual machine failures.

## Explainable AI

SHAP was used to interpret the Random Forest model.

The visualisations help identify which operating measurements have the greatest influence on model predictions.

The leading features in the overall SHAP importance plot included rotational speed, mechanical power, torque and tool wear.

## Interactive Dashboard

The Streamlit application contains five sections:

1. Dashboard Overview
2. Machine Failure Prediction
3. Anomaly Detection
4. Model Performance
5. Explainable AI

## Project Structure

```text
industrial-ai/
│
├── data/
│   ├── ai4i2020.csv
│   ├── processed_data.csv
│   └── anomaly_results.csv
│
├── eda.py
├── visualization.py
├── feature_engineering.py
├── model_training.py
├── explainability.py
├── anomaly_detection.py
├── app.py
│
├── random_forest_model.pkl
├── xgboost_model.pkl
├── isolation_forest_model.pkl
├── model_features.pkl
├── model_comparison.csv
│
├── shap_summary.png
├── shap_feature_importance.png
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd industrial-ai
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the dashboard

```bash
streamlit run app.py
```

## Limitations

- The AI4I 2020 dataset is synthetic and does not represent live industrial sensor measurements.
- Model performance on this benchmark does not guarantee performance in real industrial environments.
- The anomaly detector identifies unusual patterns, not confirmed equipment failures.
- The evaluation currently uses a stratified random train-test split. Further validation using different data splits and real-world sensor data is needed.

## Future Improvements

- Real-time sensor data integration.
- Time-series-based predictive maintenance.
- Model monitoring and retraining.
- Improved anomaly detection threshold selection.
- Individual SHAP explanations for machine predictions.
- Deployment as a cloud-hosted application.

## Project Purpose

This project demonstrates practical applications of machine learning, anomaly detection, feature engineering and explainable AI in industrial predictive maintenance.

**Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset.
