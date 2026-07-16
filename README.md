# Student Performance Predictor

A simple ML project that predicts a student's exam score based on how many hours they studied. Uses Linear Regression.

![Regression Plot](regression_plot.png)

## How it works

The idea is straightforward - there's a clear relationship between study hours and scores. I used a basic Linear Regression model to capture that pattern.

**Model equation:** `Score = 6.78 * Hours + 27.06`  
**R2 Score:** 0.9793

## Tools used

- Python 3
- pandas
- scikit-learn
- matplotlib

## Files

| File | Description |
|------|-------------|
| `load_and_explore.py` | Loads the dataset and prints basic stats |
| `visualize.py` | Creates a scatter plot of the data |
| `build_model.py` | Trains the Linear Regression model |
| `predictions.py` | Makes predictions on test data and new inputs |
| `evaluate.py` | Evaluates model performance and plots regression line |

## Setup

```bash
pip install pandas scikit-learn matplotlib
```

## Running

Just run the files in order:

```bash
python load_and_explore.py
python visualize.py
python build_model.py
python predictions.py
python evaluate.py
```

## Results

| Metric | Value |
|--------|-------|
| R2 Score | 0.9793 |
| Mean Squared Error | 9.5587 |
| Mean Absolute Error | 2.2457 |

The model does a pretty good job - it explains about 98% of the variance in scores, and predictions are off by only ~2 points on average.

## License

MIT
