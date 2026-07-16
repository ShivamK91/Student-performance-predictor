import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Dataset
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Score': [35, 45, 48, 52, 60, 68, 75, 82, 88, 95]
}

df = pd.DataFrame(data)

X = df[['Hours']]
y = df['Score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# Get predictions on test set
y_pred = model.predict(X_test)

# Calculate metrics
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("Model Evaluation")
print(f"R2 Score: {r2:.4f}")
print(f"Mean Squared Error: {mse:.4f}")
print(f"Mean Absolute Error: {mae:.4f}")

if r2 >= 0.9:
    print(f"\nGreat fit! The model explains {r2*100:.1f}% of the variance.")
elif r2 >= 0.7:
    print("\nDecent fit, but could be better.")
else:
    print("\nPoor fit. Might need more data or a different approach.")

# Plot the regression line on top of the data
plt.figure(figsize=(8, 5))

plt.scatter(df['Hours'], df['Score'], color='#6C5CE7', edgecolors='black',
            s=100, label='Actual Data')

# Draw the regression line
line_x = np.linspace(0, 11, 100).reshape(-1, 1)
line_y = model.predict(line_x)
plt.plot(line_x, line_y, color='#E74C3C', linewidth=2,
         label=f'Regression Line (R2 = {r2:.2f})')

plt.title('Student Performance Predictor', fontsize=16, fontweight='bold')
plt.xlabel('Hours Studied', fontsize=13)
plt.ylabel('Exam Score', fontsize=13)
plt.legend(fontsize=11)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('task5_regression_plot.png', dpi=150)
plt.show()

print("\nRegression plot saved.")
