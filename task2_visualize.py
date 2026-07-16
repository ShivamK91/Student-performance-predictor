import pandas as pd
import matplotlib.pyplot as plt

# Dataset
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Score': [35, 45, 48, 52, 60, 68, 75, 82, 88, 95]
}

df = pd.DataFrame(data)

# Plot hours vs score
plt.figure(figsize=(8, 5))
plt.scatter(df['Hours'], df['Score'], color='#6C5CE7', edgecolors='black', s=100)

plt.title('Hours Studied vs Exam Score', fontsize=16, fontweight='bold')
plt.xlabel('Hours Studied', fontsize=13)
plt.ylabel('Exam Score', fontsize=13)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig('task2_scatter_plot.png', dpi=150)
plt.show()

print("Scatter plot saved.")
print("We can see a clear positive trend - more hours means higher scores.")
