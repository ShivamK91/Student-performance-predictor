# 📚 Student Performance Predictor

Predict a student's exam score based on the number of hours studied using **Linear Regression**.

![Regression Plot](task5_regression_plot.png)

## 🎯 About

This project demonstrates a complete **Machine Learning pipeline** — from data loading to model evaluation — using a simple dataset of study hours vs. exam scores. It's a beginner-friendly project that walks through each step of building a predictive model.

**Model Equation:** `Score = 6.78 × Hours + 27.06`  
**R² Score:** `0.9793` (97.9% accuracy)

## 🛠️ Tech Stack

- **Python 3**
- **pandas** — Data manipulation and exploration
- **scikit-learn** — Linear Regression model, train/test split, evaluation metrics
- **matplotlib** — Data visualization

## 📁 Project Structure

```
student-performance-predictor/
│
├── task1_load_and_explore.py   # Load dataset & explore statistics
├── task2_visualize.py          # Scatter plot visualization
├── task3_build_model.py        # Train Linear Regression model
├── task4_predictions.py        # Make predictions on new data
├── task5_evaluate.py           # Evaluate model (R², MSE, MAE)
│
├── task2_scatter_plot.png      # Hours vs Score scatter plot
├── task5_regression_plot.png   # Final regression line plot
└── README.md
```

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas scikit-learn matplotlib
```

### Run the project

```bash
# Step 1: Load and explore the data
python task1_load_and_explore.py

# Step 2: Visualize the data
python task2_visualize.py

# Step 3: Build the model
python task3_build_model.py

# Step 4: Make predictions
python task4_predictions.py

# Step 5: Evaluate the model
python task5_evaluate.py
```

## 📊 Results

| Metric               | Value    |
|----------------------|----------|
| R² Score             | 0.9793   |
| Mean Squared Error   | 9.5587   |
| Mean Absolute Error  | 2.2457   |

### Sample Predictions

| Hours Studied | Predicted Score |
|---------------|-----------------|
| 3.5           | 50.81           |
| 6.5           | 71.16           |
| 11.0          | 101.69          |

## 📝 Key Takeaways

- There is a **strong positive linear relationship** between hours studied and exam scores.
- The model explains **97.9%** of the variance in scores.
- On average, predictions are off by only **~2.25 points**.

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
