from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
def d_vector(t1, t2, k):
    d_x = t1+t2*np.cos(k)
    d_y = t2*np.sin(k)
    return d_x, d_y
def winding(t1, t2, num_k=200):
    """spread k accross -pi to pi"""
    k_values = np.linspace(-np.pi, np.pi, num_k)
    d_x_values = np.zeros(num_k)
    d_y_values = np.zeros(num_k)
    for i, k in enumerate(k_values):
        d_x_values[i], d_y_values[i] = d_vector(t1, t2, k)
    return d_x_values, d_y_values
def winding_number(t1, t2, num_k=200):
    """
    Compute the winding number: total accumulated angle change of (d_x, d_y)
    around the origin, divided by 2*pi. Should come out to (near) 0 or 1.
    """
    dx, dy = winding(t1, t2, num_k)
    theta = np.arctan2(dy, dx)           # angle at each point, range (-pi, pi]
    theta_unwrapped = np.unwrap(theta)   # fixes the artificial -pi/pi jump
    total_change = theta_unwrapped[-1] - theta_unwrapped[0]
    return total_change / (2 * np.pi)
def create_dataset(size = 2000):
    t1_values = np.random.uniform(0, 2, size)
    t2_values = np.random.uniform(0, 2, size)
    labels = np.zeros(size)
    for i in range(size):
        labels[i] = round(winding_number(t1_values[i], t2_values[i]))
    df = pd.DataFrame({"t1": t1_values, "t2": t2_values, "label": labels})
    return df
df = create_dataset()
X = df[['t1', 't2']]
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# create model
model = LogisticRegression()
model.fit(X_train, y_train)
# test
accuracy = model.score(X_test, y_test)
print("Test accuracy:", accuracy)
# plotting
t1_grid, t2_grid = np.meshgrid(np.linspace(0, 2, 300), np.linspace(0, 2, 300))
grid_points = np.column_stack([t1_grid.ravel(), t2_grid.ravel()])
grid_predictions = model.predict(pd.DataFrame(grid_points, columns=['t1', 't2']))
grid_predictions = grid_predictions.reshape(t1_grid.shape)

plt.contourf(t1_grid, t2_grid, grid_predictions, levels=[-0.5, 0.5, 1.5], colors=['#6b8fd4', '#d46b6b'], alpha=0.4)
plt.scatter(df['t1'], df['t2'], c=df['label'], cmap='coolwarm', s=6)
plt.xlabel('t1')
plt.ylabel('t2')
plt.savefig('LogisticRegression.png', dpi=150)
plt.plot([0, 2], [0, 2], 'k--', linewidth=1.5, label='true boundary (t1=t2)')
plt.legend()
plt.title(f'Decision boundary (test accuracy = {accuracy:.4f})')
plt.gca().set_aspect('equal')
