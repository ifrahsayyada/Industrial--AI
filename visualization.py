
import pandas as pd
import matplotlib

# Save graphs without opening separate windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import os

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/processed_data.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# Create folder for visualisations
os.makedirs("visualizations", exist_ok=True)

sns.set_theme(style="whitegrid")


# ==========================================
# 2. MACHINE FAILURE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Machine failure"
)

plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = Normal, 1 = Failure)")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig(
    "visualizations/failure_distribution.png",
    dpi=300
)
plt.close()


# ==========================================
# 3. AIR TEMPERATURE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Air temperature [K]",
    bins=30,
    kde=True
)

plt.title("Air Temperature Distribution")
plt.xlabel("Air Temperature (K)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(
    "visualizations/air_temperature.png",
    dpi=300
)
plt.close()


# ==========================================
# 4. PROCESS TEMPERATURE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Process temperature [K]",
    bins=30,
    kde=True
)

plt.title("Process Temperature Distribution")
plt.xlabel("Process Temperature (K)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(
    "visualizations/process_temperature.png",
    dpi=300
)
plt.close()


# ==========================================
# 5. ROTATIONAL SPEED DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Rotational speed [rpm]",
    bins=30,
    kde=True
)

plt.title("Rotational Speed Distribution")
plt.xlabel("Rotational Speed (rpm)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(
    "visualizations/rotational_speed.png",
    dpi=300
)
plt.close()


# ==========================================
# 6. TORQUE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Torque [Nm]",
    bins=30,
    kde=True
)

plt.title("Torque Distribution")
plt.xlabel("Torque (Nm)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(
    "visualizations/torque_distribution.png",
    dpi=300
)
plt.close()


# ==========================================
# 7. TOOL WEAR DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="Tool wear [min]",
    bins=30,
    kde=True
)

plt.title("Tool Wear Distribution")
plt.xlabel("Tool Wear (minutes)")
plt.ylabel("Frequency")

plt.tight_layout()
plt.savefig(
    "visualizations/tool_wear.png",
    dpi=300
)
plt.close()


# ==========================================
# 8. CORRELATION HEATMAP
# ==========================================

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig(
    "visualizations/correlation_heatmap.png",
    dpi=300
)
plt.close()


# ==========================================
# 9. COMPLETION
# ==========================================

print("\nVISUALIZATION COMPLETED SUCCESSFULLY!")

print("Generated graphs:")

print("1. Failure distribution")
print("2. Air temperature distribution")
print("3. Process temperature distribution")
print("4. Rotational speed distribution")
print("5. Torque distribution")
print("6. Tool wear distribution")
print("7. Correlation heatmap")
