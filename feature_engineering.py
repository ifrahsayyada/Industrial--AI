
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

# Remove unnecessary identifier columns
df.drop(columns=["UDI", "Product ID"], inplace=True)

# Create new features
df["Temperature Difference [K]"] = (
    df["Process temperature [K]"] - df["Air temperature [K]"]
)

# Torque is in Nm and rotational speed is in rpm.
# Convert mechanical power to kW.
df["Mechanical Power [kW]"] = (
    df["Torque [Nm]"] * df["Rotational speed [rpm]"]
    * 2 * np.pi / 60 / 1000
)

# Create tool wear categories
df["Tool Wear Category"] = pd.cut(
    df["Tool wear [min]"],
    bins=[-1, 100, 200, float("inf")],
    labels=["Low", "Medium", "High"]
)

# Save engineered dataset
df.to_csv("data/processed_data.csv", index=False)

print("FEATURE ENGINEERING COMPLETED!")
print("\nNew features:")
print(df[[
    "Temperature Difference [K]",
    "Mechanical Power [kW]",
    "Tool Wear Category"
]].head())

print("\nProcessed dataset shape:", df.shape)
