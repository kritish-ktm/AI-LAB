
import numpy as np

# Neuron parameters
inputs = np.array([2, 3, 4])
weights = np.array([0.5, 0.3, 0.2])
bias = -5

# Activation functions
def linear(x):
    return x

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

# Weighted sum
z = np.dot(inputs, weights) + bias

# Apply activation functions
print("Weighted sum:", round(z, 4))
print("Linear:", round(linear(z), 4))
print("ReLU:", round(relu(z), 4))
print("Sigmoid:", round(sigmoid(z), 4))
print("Tanh:", round(tanh(z), 4))


import matplotlib.pyplot as plt

# Generate 200 values between -5 and 5
x = np.linspace(-5, 5, 200)

# Plot activation functions
plt.plot(x, linear(x), label="Linear")
plt.plot(x, relu(x), label="ReLU")
plt.plot(x, sigmoid(x), label="Sigmoid")
plt.plot(x, tanh(x), label="Tanh")

plt.title("AI Lab - Activation Functions")
plt.xlabel("Input")
plt.ylabel("Output")
plt.axhline(0, color="gray")
plt.axvline(0, color="gray")
plt.legend()
plt.grid(True)
plt.show()
