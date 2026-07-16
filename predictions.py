import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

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

# Predict on test set
y_pred = model.predict(X_test)

print("Test set predictions:")
print(f"{'Hours':>8}  {'Actual':>8}  {'Predicted':>10}")
for hours, actual, predicted in zip(X_test['Hours'], y_test, y_pred):
    print(f"{hours:>8}  {actual:>8}  {predicted:>10.2f}")

# Try predicting for some new values
new_hours = pd.DataFrame({'Hours': [3.5, 6.5, 11, 12]})
predictions = model.predict(new_hours)

print("\nPredictions for new inputs:")
print(f"{'Hours':>8}  {'Predicted Score':>15}")
for h, p in zip(new_hours['Hours'], predictions):
    print(f"{h:>8}  {p:>15.2f}")
