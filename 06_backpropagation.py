
import numpy as np
import matplotlib.pyplot as plt

# 1. Training dataset (XOR)
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])

# 2. Reproducible random initialization
np.random.seed(42)

W1 = np.random.randn(2, 4)
b1 = np.zeros((1, 4))

W2 = np.random.randn(4, 1)
b2 = np.zeros((1, 1))

# 3. Activation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

# 4. Binary cross-entropy loss
def binary_cross_entropy(y_true, y_pred):
    epsilon = 1e-10
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    return -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )

# 5. Hyperparameters
learning_rate = 0.1
epochs = 10000
n = len(X)

loss_history = []

# 6. Training loop
for epoch in range(epochs):

    # ---- FORWARD PROPAGATION ----

    Z1 = X @ W1 + b1
    A1 = tanh(Z1)

    Z2 = A1 @ W2 + b2
    A2 = sigmoid(Z2)

    # Calculate loss
    loss = binary_cross_entropy(y, A2)
    loss_history.append(loss)

    # ---- BACKPROPAGATION ----

    # Output layer gradients
    dZ2 = A2 - y
    dW2 = (A1.T @ dZ2) / n
    db2 = np.mean(dZ2, axis=0, keepdims=True)

    # Hidden layer gradients
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * (1 - A1 ** 2)

    dW1 = (X.T @ dZ1) / n
    db1 = np.mean(dZ1, axis=0, keepdims=True)

    # ---- GRADIENT DESCENT ----

    W1 -= learning_rate * dW1
    b1 -= learning_rate * db1

    W2 -= learning_rate * dW2
    b2 -= learning_rate * db2

    if epoch % 1000 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.6f}")

# 7. Final predictions
hidden = tanh(X @ W1 + b1)
predictions = sigmoid(hidden @ W2 + b2)

classes = (predictions >= 0.5).astype(int)

print("\nTraining complete!")
print("\nPredicted probabilities:")
print(predictions)

print("\nPredicted classes:")
print(classes)

print("\nExpected classes:")
print(y)

accuracy = np.mean(classes == y)
print(f"\nAccuracy: {accuracy * 100:.2f}%")

# Save the trained model
np.savez(
    "xor_model.npz",
    W1=W1,
    b1=b1,
    W2=W2,
    b2=b2
)

print("Model saved successfully!")

# 8. Visualize training loss
plt.plot(loss_history)
plt.title("AI Lab - XOR Neural Network")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.grid(True)
plt.show()


# Create a grid of input combinations
xx, yy = np.meshgrid(
    np.linspace(-0.2, 1.2, 200),
    np.linspace(-0.2, 1.2, 200)
)

grid = np.c_[xx.ravel(), yy.ravel()]

# Predict every point in the grid
hidden_grid = tanh(grid @ W1 + b1)
output_grid = sigmoid(hidden_grid @ W2 + b2)

# Restore the original grid shape
Z = output_grid.reshape(xx.shape)

# Plot the decision boundary
plt.contourf(
    xx, yy, Z,
    levels=50,
    cmap="coolwarm_r",
    alpha=0.8
)

plt.colorbar(label="Predicted probability")

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y.ravel(),
    cmap="coolwarm_r",
    edgecolors="black",
    s=150
)

plt.title("AI Lab - XOR Decision Boundary")
plt.xlabel("Input 1")
plt.ylabel("Input 2")
plt.show()
