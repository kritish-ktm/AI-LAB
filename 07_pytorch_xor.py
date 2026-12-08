
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Reproducibility
torch.manual_seed(42)

# 2. Training dataset
X = torch.tensor([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=torch.float32)

y = torch.tensor([
    [0],
    [1],
    [1],
    [0]
], dtype=torch.float32)

# 3. Define the neural network
class XORNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.hidden = nn.Linear(2, 4)
        self.activation = nn.Tanh()
        self.output = nn.Linear(4, 1)

    def forward(self, x):
        x = self.hidden(x)
        x = self.activation(x)
        x = self.output(x)

        return x

# 4. Create the model
model = XORNetwork()

print("Model architecture:")
print(model)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("\nTotal parameters:", total_parameters)

# 5. Loss function and optimizer
criterion = nn.BCEWithLogitsLoss()

learning_rate = 0.03
epochs = 2000

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
)

loss_history = []

# 6. Training loop
model.train()

for epoch in range(epochs):

    # Clear previous gradients
    optimizer.zero_grad()

    # Forward propagation
    logits = model(X)

    # Calculate loss
    loss = criterion(logits, y)

    # Check numerical stability
    if not torch.isfinite(loss).item():
        raise RuntimeError(
            f"Training diverged at epoch {epoch}"
        )

    # Automatic backpropagation
    loss.backward()

    # Update parameters
    optimizer.step()

    loss_history.append(loss.item())

    if epoch % 200 == 0:
        print(
            f"Epoch {epoch}, "
            f"Loss: {loss.item():.6f}"
        )

# 7. Evaluate the trained model
model.eval()

with torch.no_grad():

    logits = model(X)

    probabilities = torch.sigmoid(logits)

    predictions = (
        probabilities >= 0.5
    ).float()

    accuracy = (
        predictions == y
    ).float().mean().item()

print("\nTraining complete!")

print("\nPredicted probabilities:")
print(probabilities)

print("\nPredicted classes:")
print(predictions)

print("\nExpected classes:")
print(y)

print(f"\nAccuracy: {accuracy * 100:.2f}%")

# 8. Save the trained model
model_path = (
    Path(__file__).resolve().parent
    / "xor_pytorch.pth"
)

torch.save(model.state_dict(), model_path)

print("\nModel saved successfully!")
print("Model location:", model_path)

# 9. Visualize training loss
plt.figure(figsize=(8, 5))

plt.plot(loss_history)

plt.title("AI Lab - PyTorch XOR Training")
plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.grid(True)
plt.tight_layout()
plt.show()
