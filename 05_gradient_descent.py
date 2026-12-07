
import numpy as np
import matplotlib.pyplot as plt

# Loss function
def loss(w):
    return (w - 3) ** 2

# Derivative of the loss function
def gradient(w):
    return 2 * (w - 3)

# Initial parameter
weight = 7.0

# Hyperparameters
learning_rate = 0.1
epochs = 50

# Store training history
loss_history = []
weight_history = []

# Training loop
for epoch in range(epochs):

    # Calculate loss
    current_loss = loss(weight)

    # Calculate gradient
    grad = gradient(weight)

    # Update the weight
    weight = weight - learning_rate * grad

    # Store results after the update
    loss_history.append(loss(weight))
    weight_history.append(weight)

    if epoch % 10 == 0:
        print(
            f"Epoch {epoch + 1}: "
            f"Weight = {weight:.6f}, "
            f"Loss = {loss(weight):.6f}"
        )

print("\nTraining complete!")
print("Final weight:", weight)
print("Final loss:", loss(weight))

# Visualize training
plt.plot(range(1, epochs + 1), loss_history)
plt.title("AI Lab - Gradient Descent")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.show()
