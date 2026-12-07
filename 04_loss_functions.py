
import numpy as np
import matplotlib.pyplot as plt

# Training data
actual = np.array([1500, 2100, 2700, 3300, 3900])

# Model predictions
predicted = np.array([1400, 2300, 2600, 3400, 3700])

# Loss functions
def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def rmse(y_true, y_pred):
    return np.sqrt(mse(y_true, y_pred))

# Calculate prediction errors
errors = predicted - actual

print("Actual values:", actual)
print("Predictions:", predicted)
print("Errors:", errors)

print("\nLoss function results:")
print("MAE:", mae(actual, predicted))
print("MSE:", mse(actual, predicted))
print("RMSE:", rmse(actual, predicted))

# Input features
area = np.array([50, 70, 90, 110, 130])

# Test different model weights
weights = np.linspace(0, 60, 200)

losses = []

# Keep bias fixed at zero
bias = 0

for weight in weights:
    predictions = area * weight + bias
    loss = mse(actual, predictions)
    losses.append(loss)

# Find the best tested weight
best_index = np.argmin(losses)

print("\nBest tested weight:", weights[best_index])
print("Minimum tested loss:", losses[best_index])

# Visualize the loss landscape
plt.plot(weights, losses, label="MSE Loss")

plt.scatter(
    weights[best_index],
    losses[best_index],
    color="red",
    label="Best tested weight"
)

plt.title("AI Lab - Loss Landscape")
plt.xlabel("Model Weight")
plt.ylabel("Mean Squared Error")
plt.legend()
plt.grid(True)
plt.show()

