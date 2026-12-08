
import torch

# Create a trainable parameter
w = torch.tensor(7.0, requires_grad=True)

# Forward propagation
loss = (w - 3) ** 2

print("Weight:", w.item())
print("Loss:", loss.item())

# Automatic backpropagation
loss.backward()

print("Calculated gradient:", w.grad.item())

# Update the weight
learning_rate = 0.1

with torch.no_grad():
    w -= learning_rate * w.grad

# Clear the gradient
w.grad.zero_()

print("Updated weight:", w.item())
print("New loss:", ((w - 3) ** 2).item())
