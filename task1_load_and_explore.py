"""
Student Performance Predictor — Task 1: Load and Explore the Data
=================================================================
Goal: Create a small dataset containing "Hours Studied" and "Exam Score",
      then inspect the data to understand its structure.
"""

import pandas as pd

# ── 1. Create a simple dataset ──────────────────────────────────────────────
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Score': [35, 45, 48, 52, 60, 68, 75, 82, 88, 95]
}

df = pd.DataFrame(data)

# ── 2. Explore the data ─────────────────────────────────────────────────────

# 2a. View the first 5 rows
print("First 5 rows:")
print(df.head())

# 2b. Shape of the dataset (rows, columns)
print(f"\nDataset shape: {df.shape[0]} rows × {df.shape[1]} columns")

# 2c. Data types and non-null counts
print("\nData info:")
print(df.info())

# 2d. Check for missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# 2e. Basic descriptive statistics (mean, min, max, std, etc.)
print("\nData statistics:")
print(df.describe())
