
import numpy as np
import matplotlib.pyplot as plt

# 1. Training data
# Area divided by 100 for numerical stability
X = np.array([50, 70, 90, 110, 130]) / 100

# Prices in millions of DKK
y = np.array([1.5, 2.1, 2.7, 3.3, 3.9])

# 2. Initialize model parameters
w = 0.0
b = 0.0

# 3. Hyperparameters
learning_rate = 0.1
epochs = 1000

# Store training history
loss_history = []

# 4. Training loop
for epoch in range(epochs):

    # Forward propagation
    predictions = w * X + b

    # Calculate errors
    errors = predictions - y

    # Calculate loss
    loss = np.mean(errors ** 2)

    # Check for numerical instability
    if not np.isfinite(loss):
        print(f"Training diverged at epoch {epoch}")
        print("Try reducing the learning rate.")
        raise SystemExit(1)

    # Calculate gradients
    dw = 2 * np.mean(X * errors)
    db = 2 * np.mean(errors)

    # Update parameters using gradient descent
    w = w - learning_rate * dw
    b = b - learning_rate * db

    # Store loss
    loss_history.append(loss)

    # Print training progress
    if epoch % 200 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.8f}")

# 5. Final training results
final_predictions = w * X + b
final_loss = np.mean((final_predictions - y) ** 2)

print("\nTraining complete!")
print("Learned weight:", w)
print("Learned bias:", b)
print("Final loss:", final_loss)

# 6. Make a new prediction
new_area = 100
scaled_area = new_area / 100

prediction = w * scaled_area + b

print(f"\nHouse area: {new_area} m²")
print(f"Predicted price: {prediction:.4f} million DKK")
print(f"Predicted price in DKK: {prediction * 1000000:,.2f}")

# 7. Visualize the trained model
plt.figure(figsize=(8, 5))

plt.scatter(
    X * 100,
    y,
    label="Training data",
    color="blue"
)

plt.plot(
    X * 100,
    w * X + b,
    label="Trained model",
    color="red"
)

plt.scatter(
    new_area,
    prediction,
    color="green",
    label="New prediction",
    s=100
)

plt.xlabel("Floor area (m²)")
plt.ylabel("Price (million DKK)")
plt.title("AI Lab - Trained Model")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 8. Visualize the training loss
plt.figure(figsize=(8, 5))

plt.plot(loss_history, color="blue")

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("AI Lab - Training Loss")
plt.grid(True)
plt.tight_layout()
plt.show()
