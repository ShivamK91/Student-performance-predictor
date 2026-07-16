"""
Student Performance Predictor — Task 3: Build a Linear Regression Model
=======================================================================
Goal: Train a Linear Regression model using scikit-learn to learn the
      relationship between Hours Studied and Exam Score.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ── 1. Create the dataset ───────────────────────────────────────────────────
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Score': [35, 45, 48, 52, 60, 68, 75, 82, 88, 95]
}

df = pd.DataFrame(data)

# ── 2. Prepare features (X) and target (y) ──────────────────────────────────
X = df[['Hours']]   # Feature — must be 2D for scikit-learn
y = df['Score']      # Target

# ── 3. Split into training and testing sets (80% train, 20% test) ───────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

# ── 4. Create and train the model ──────────────────────────────────────────
model = LinearRegression()
model.fit(X_train, y_train)

print("\n[OK] Model trained successfully!")
print(f"\nModel coefficients:")
print(f"  Slope (m)     = {model.coef_[0]:.4f}")
print(f"  Intercept (b) = {model.intercept_:.4f}")
print(f"\nEquation: Score = {model.coef_[0]:.2f} × Hours + {model.intercept_:.2f}")
