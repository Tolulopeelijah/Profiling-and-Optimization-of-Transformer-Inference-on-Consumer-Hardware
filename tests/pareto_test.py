
import matplotlib.pyplot as plt
import numpy as np

# Generate a realistic Pareto frontier
np.random.seed(42)
n_points = 30

# Create points with trade-off (minimization)
x = np.linspace(1, 10, n_points)
# y decreases as x increases (trade-off), plus noise
y = 100 / x + np.random.normal(0, 3, n_points)

# Make some points worse
points = np.column_stack([x, y])
points[15:20] += np.random.randn(5, 2) * 5

# Find Pareto frontier
from scipy.spatial import cKDTree

is_dominated = np.zeros(n_points, dtype=bool)
for i in range(n_points):
    for j in range(n_points):
        if i != j:
            # j dominates i if j has lower or equal values in both dims
            if (points[j, 0] <= points[i, 0] and 
                points[j, 1] <= points[i, 1] and
                (points[j, 0] < points[i, 0] or points[j, 1] < points[i, 1])):
                is_dominated[i] = True
                break

frontier_mask = ~is_dominated

plt.figure(figsize=(12, 5))

# Plot 1: All points
plt.subplot(1, 2, 1)
plt.scatter(points[:, 0], points[:, 1], c='lightblue', alpha=0.6, s=50)
plt.scatter(points[frontier_mask, 0], points[frontier_mask, 1], 
            c='red', s=80, alpha=0.8, label='Pareto frontier')
frontier_points = points[frontier_mask]
# Sort for line plot
sort_idx = np.argsort(frontier_points[:, 0])
plt.plot(frontier_points[sort_idx, 0], frontier_points[sort_idx, 1], 
         'r--', alpha=0.5, linewidth=2)
plt.xlabel('Objective 1 (lower better)')
plt.ylabel('Objective 2 (lower better)')
plt.title('All Points + Pareto Frontier')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Only frontier points to highlight incomparability
plt.subplot(1, 2, 2)
for i, (x_i, y_i) in enumerate(frontier_points):
    plt.scatter(x_i, y_i, c='red', s=100, alpha=0.8)
    # Draw comparison arrows to other frontier points
    for j, (x_j, y_j) in enumerate(frontier_points):
        if i != j:
            if x_i < x_j and y_i > y_j:
                # Point i better on obj1, worse on obj2 -> incomparable
                plt.annotate('', xy=(x_j, y_j), xytext=(x_i, y_i),
                           arrowprops=dict(arrowstyle='<->', 
                                         color='gray', alpha=0.5,
                                         connectionstyle='arc3,rad=.3'))
                # Label the relationship
                mid_x, mid_y = (x_i + x_j)/2, (y_i + y_j)/2
                plt.text(mid_x, mid_y, 'incomparable', 
                        fontsize=8, ha='center', alpha=0.6)

plt.xlabel('Objective 1 (lower better)')
plt.ylabel('Objective 2 (lower better)')
plt.title('Pareto Frontier Only\n(Arrows show incomparable pairs)')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"Frontier contains {sum(frontier_mask)} non-dominated points")
print("\nAny two frontier points are either:")
print("  • Incomparable (each better in one objective)")
print("  • Or one is strictly better in all objectives (rare on true frontier)")