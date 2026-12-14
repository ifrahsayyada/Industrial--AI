
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/processed_data.csv")

print("\nDATASET LOADED")
print("Dataset shape:", df.shape)


# ==========================================
# 2. SEPARATE INPUTS AND TARGET
# ==========================================

target = "Machine failure"

# These columns must not be used as input features.
# They directly identify specific failure modes.
columns_to_remove = [
    "UDI",
    "Product ID",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

X = df.drop(
    columns=columns_to_remove,
    errors="ignore"
)

y = df[target]

# Verify that target and failure indicators are absent.
for column in ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]:
    assert column not in X.columns, f"Leakage detected: {column}"

print("\nLEAKAGE CHECK PASSED")
print("Input features:")
print(X.columns.tolist())

print("\nTarget distribution:")
print(y.value_counts())


# ==========================================
# 3. CONVERT CATEGORICAL DATA
# ==========================================

# Convert text categories into numerical columns.
X = pd.get_dummies(X, drop_first=True)

print("\nFeatures after encoding:", X.shape[1])


# ==========================================
# 4. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING AND TESTING SPLIT")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 5. TRAIN RANDOM FOREST
# ==========================================

rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)


# ==========================================
# 6. TRAIN XGBOOST
# ==========================================

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=negative_count / positive_count,
    eval_metric="logloss",
    random_state=42
)

# NumPy arrays avoid XGBoost column-name restrictions.
xgb_model.fit(
    X_train.to_numpy(),
    y_train.to_numpy()
)


# ==========================================
# 7. EVALUATE MODELS
# ==========================================

models = {
    "Random Forest": rf_model,
    "XGBoost": xgb_model
}

results = []

for name, model in models.items():

    if name == "XGBoost":
        X_test_input = X_test.to_numpy()
    else:
        X_test_input = X_test

    predictions = model.predict(X_test_input)
    probabilities = model.predict_proba(X_test_input)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, probabilities)
    pr_auc = average_precision_score(y_test, probabilities)

    print("\n====================================")
    print(name.upper())
    print("====================================")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("PR-AUC:", round(pr_auc, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc
    })


# ==========================================
# 8. SAVE MODELS AND RESULTS
# ==========================================

joblib.dump(rf_model, "random_forest_model.pkl")
joblib.dump(xgb_model, "xgboost_model.pkl")

joblib.dump(
    list(X.columns),
    "model_features.pkl"
)

comparison = pd.DataFrame(results)

comparison.to_csv(
    "model_comparison.csv",
    index=False
)

print("\n====================================")
print("FINAL MODEL COMPARISON")
print("====================================")

print(comparison.to_string(index=False))

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")

print("\nFiles saved:")
print("1. random_forest_model.pkl")
print("2. xgboost_model.pkl")
print("3. model_features.pkl")
print("4. model_comparison.csv")
