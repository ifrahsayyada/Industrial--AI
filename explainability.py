
import pandas as pd
import joblib
import shap
import matplotlib

# Use a non-GUI backend to avoid the Tkinter window error
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# 1. Load dataset and trained model
df = pd.read_csv("data/processed_data.csv")

model = joblib.load("random_forest_model.pkl")
feature_names = joblib.load("model_features.pkl")

print("Dataset and model loaded successfully!")

# 2. Prepare input features
columns_to_remove = [
    "UDI", "Product ID", "Machine failure",
    "TWF", "HDF", "PWF", "OSF", "RNF"
]

X = df.drop(columns=columns_to_remove, errors="ignore")
X = pd.get_dummies(X, drop_first=True)
X = X.reindex(columns=feature_names, fill_value=0)

X_sample = X.sample(n=500, random_state=42)

print("Features prepared:", X_sample.shape)

# 3. Calculate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_sample)

if isinstance(shap_values, list):
    failure_shap_values = shap_values[1]
elif getattr(shap_values, "ndim", 0) == 3:
    failure_shap_values = shap_values[:, :, 1]
else:
    failure_shap_values = shap_values

print("SHAP values calculated successfully!")

# 4. SHAP summary plot
shap.summary_plot(
    failure_shap_values,
    X_sample,
    show=False
)

plt.title("SHAP Feature Impact on Machine Failure")
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=300, bbox_inches="tight")
plt.close()

# 5. SHAP feature importance plot
shap.summary_plot(
    failure_shap_values,
    X_sample,
    plot_type="bar",
    show=False
)

plt.title("Overall SHAP Feature Importance")
plt.tight_layout()
plt.savefig(
    "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nSHAP EXPLAINABILITY COMPLETED!")
print("Saved:")
print("1. shap_summary.png")
print("2. shap_feature_importance.png")
