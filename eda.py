
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

print("\n===== DATASET SHAPE =====")
print(df.shape)

print("\n===== FIRST FIVE ROWS =====")
print(df.head())

print("\n===== DATASET INFORMATION =====")
df.info()

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

print("\n===== MACHINE FAILURE DISTRIBUTION =====")
print(df["Machine failure"].value_counts())

print("\nEDA COMPLETED SUCCESSFULLY!")
