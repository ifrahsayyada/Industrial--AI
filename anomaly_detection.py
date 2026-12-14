
import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest

# ==========================================
# 1. LOAD DATA
# ==========================================

df = pd.read_csv("data/processed_data.csv")

print("Dataset loaded:", df.shape)


# ==========================================
# 2. PREPARE FEATURES
# ==========================================

# Remove target, failure indicators and identifiers.
# These columns must not be used for anomaly detection.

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

# Convert categorical columns into numerical columns.
X = pd.get_dummies(X, drop_first=True)

print("Features prepared:", X.shape)


# ==========================================
# 3. TRAIN ISOLATION FOREST
# ==========================================

model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)

model.fit(X)

print("Isolation Forest trained successfully!")


# ==========================================
# 4. DETECT ANOMALIES
# ==========================================

predictions = model.predict(X)

# 1 = Normal observation
# -1 = Anomaly

df["Anomaly Status"] = predictions

df["Anomaly Label"] = df["Anomaly Status"].map({
    1: "Normal",
    -1: "Anomaly"
})

# Higher score means more unusual.
df["Anomaly Score"] = -model.decision_function(X)


# ==========================================
# 5. SUMMARISE RESULTS
# ==========================================

print("\nANOMALY DETECTION RESULTS")

print(df["Anomaly Label"].value_counts())


# ==========================================
# 6. COMPARE WITH ACTUAL FAILURES
# ==========================================

print("\nActual failure vs anomaly detection:")

print(pd.crosstab(
    df["Machine failure"],
    df["Anomaly Label"],
    rownames=["Actual Machine Failure"],
    colnames=["Detected Status"]
))


# ==========================================
# 7. SAVE RESULTS
# ==========================================

joblib.dump(
    model,
    "isolation_forest_model.pkl"
)

df.to_csv(
    "data/anomaly_results.csv",
    index=False
)

print("\nANOMALY DETECTION COMPLETED!")

print("Saved:")
print("1. isolation_forest_model.pkl")
print("2. data/anomaly_results.csv")
