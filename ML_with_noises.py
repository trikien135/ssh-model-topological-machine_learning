import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

def d_vector(t1, t2, k):
    d_x = t1 + t2*np.cos(k)
    d_y = t2*np.sin(k)
    return d_x, d_y

def winding(t1, t2, num_k=200):
    k_values = np.linspace(-np.pi, np.pi, num_k)
    d_x_values = np.zeros(num_k)
    d_y_values = np.zeros(num_k)
    for i, k in enumerate(k_values):
        d_x_values[i], d_y_values[i] = d_vector(t1, t2, k)
    return d_x_values, d_y_values

def winding_number(t1, t2, num_k=200):
    dx, dy = winding(t1, t2, num_k)
    theta = np.arctan2(dy, dx)
    theta_unwrapped = np.unwrap(theta)
    total_change = theta_unwrapped[-1] - theta_unwrapped[0]
    return total_change / (2 * np.pi)

def create_dataset(size=2000):
    rng = np.random.default_rng(42)
    t1_values = rng.uniform(0, 2, size)
    t2_values = rng.uniform(0, 2, size)
    labels = np.zeros(size)
    for i in range(size):
        labels[i] = round(winding_number(t1_values[i], t2_values[i]))
    return pd.DataFrame({"t1": t1_values, "t2": t2_values, "label": labels})

# train the model
df = create_dataset()
X = df[['t1', 't2']]
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)
boundary_values = np.linspace(0.2, 1.8, 300)

noise_levels = [0.0, 0.01, 0.05, 0.1, 0.2, 0.3]
accuracies = []

for sigma in noise_levels:
    correct = 0
    for t in boundary_values:
        #add noise to this one point
        t1_noisy = t + np.random.normal(0, sigma)
        t2_noisy = t + np.random.normal(0, sigma)

        # get the true label and the model's prediction
        true_label = round(winding_number(t1_noisy, t2_noisy))
        pred_label = model.predict(pd.DataFrame([[t1_noisy, t2_noisy]], columns=['t1','t2']))[0]

        if true_label == pred_label:
            correct += 1

    accuracy = correct / len(boundary_values)
    accuracies.append(accuracy)
    print(f"noise sigma={sigma}, accuracy={accuracy:.3f}")
    #plotting
plt.plot(noise_levels, accuracies, marker='o')
plt.xlabel('disorder strength (noise std dev added to t1, t2)')
plt.ylabel('accuracy on points starting at the boundary')
plt.title('Model accuracy near the transition vs disorder strength')
plt.savefig('disorder_robustness.png', dpi=150)
