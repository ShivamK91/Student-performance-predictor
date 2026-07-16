"""
Student Performance Predictor — Task 2: Visualize the Data
==========================================================
Goal: Create a scatter plot of Hours vs Score to visually inspect the
      relationship before building a model.
"""

import pandas as pd
import matplotlib.pyplot as plt

# ── 1. Create the dataset ───────────────────────────────────────────────────
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Score': [35, 45, 48, 52, 60, 68, 75, 82, 88, 95]
}

df = pd.DataFrame(data)

# ── 2. Scatter plot ─────────────────────────────────────────────────────────
plt.figure(figsize=(8, 5))
plt.scatter(df['Hours'], df['Score'], color='#6C5CE7', edgecolors='black',
            s=100, zorder=5)

plt.title('Hours Studied vs Exam Score', fontsize=16, fontweight='bold')
plt.xlabel('Hours Studied', fontsize=13)
plt.ylabel('Exam Score', fontsize=13)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('task2_scatter_plot.png', dpi=150)
plt.show()

print("[OK] Scatter plot saved as task2_scatter_plot.png")
print("\nObservation: There is a clear positive linear relationship -")
print("as hours studied increase, exam scores increase too.")
