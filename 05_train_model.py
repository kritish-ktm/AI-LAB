
import numpy as np
import matplotlib.pyplot as plt

# Training data
# Area divided by 100 for numerical stability
X = np.array([50, 70, 90, 110, 130]) / 100

# Prices in millions of DKK
y = np.array([1.5, 2.1, 2.7, 3.3, 3.9])

# Initialize model parameters
w = 0.0
b = 0.0

# Hyperparameters
learning_rate = 1.0
epochs = 1000

loss_history = []

for epoch in range(epochs):

    # 1. Forward propagation
    predictions = w * X + b

    # 2. Calculate errors
    errors = predictions - y

    # 3. Calculate loss
    loss = np.mean(errors ** 2)

    # 4. Calculate gradients
    dw = 2 * np.mean(X * errors)
    db = 2 * np.mean(errors)

    # 5. Update parameters
    w = w - learning_rate * dw
    b = b - learning_rate * db

    loss_history.append(loss)

    if epoch % 200 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.8f}")

print("\nTraining complete!")
print("Learned weight:", w)
print("Learned bias:", b)

# Make a new prediction
new_area = 100 / 100
prediction = w * new_area + b

print("Predicted price:", prediction, "million DKK")

# Visualize the trained model
plt.scatter(X * 100, y, label="Training data")
plt.plot(X * 100, w * X + b, label="Trained model")

plt.xlabel("Floor area (m²)")
plt.ylabel("Price (million DKK)")
plt.title("AI Lab - Trained Model")
plt.legend()
plt.grid(True)
plt.show()

# Visualize the loss
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("AI Lab - Training Loss")
plt.grid(True)
plt.show()
