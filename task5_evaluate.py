"""
Student Performance Predictor — Task 5: Evaluate the Model
==========================================================
Goal: Measure how well the model performs using R² Score and
      Mean Squared Error (MSE), and visualize the regression line.
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ── 1. Create the dataset ───────────────────────────────────────────────────
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Score': [35, 45, 48, 52, 60, 68, 75, 82, 88, 95]
}

df = pd.DataFrame(data)

# ── 2. Train the model ─────────────────────────────────────────────────────
X = df[['Hours']]
y = df['Score']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# ── 3. Evaluate on test data ───────────────────────────────────────────────
y_pred = model.predict(X_test)

r2  = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("=" * 40)
print("       MODEL EVALUATION RESULTS")
print("=" * 40)
print(f"  R² Score           : {r2:.4f}")
print(f"  Mean Squared Error : {mse:.4f}")
print(f"  Mean Absolute Error: {mae:.4f}")
print("=" * 40)

if r2 >= 0.9:
    print("  [OK] Excellent fit! The model explains")
    print(f"    {r2*100:.1f}% of the variance in scores.")
elif r2 >= 0.7:
    print("  [OK] Good fit.")
else:
    print("  [!] The model may need more data or features.")

# ── 4. Visualize: Scatter plot + Regression line ────────────────────────────
plt.figure(figsize=(8, 5))

# All data points
plt.scatter(df['Hours'], df['Score'], color='#6C5CE7', edgecolors='black',
            s=100, label='Actual Data', zorder=5)

# Regression line (predict across full range)
import numpy as np
line_x = np.linspace(0, 11, 100).reshape(-1, 1)
line_y = model.predict(line_x)

plt.plot(line_x, line_y, color='#E74C3C', linewidth=2,
         label=f'Regression Line (R² = {r2:.2f})')

plt.title('Student Performance Predictor — Final Model', fontsize=16,
          fontweight='bold')
plt.xlabel('Hours Studied', fontsize=13)
plt.ylabel('Exam Score', fontsize=13)
plt.legend(fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('task5_regression_plot.png', dpi=150)
plt.show()

print("\n[OK] Regression plot saved as task5_regression_plot.png")
