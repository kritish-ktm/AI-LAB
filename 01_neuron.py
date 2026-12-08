
import numpy as np

# Input values
inputs = np.array([2, 3, 4])

# Weights
weights = np.array([0.5, 0.3, 0.2])

# Bias
bias = -1

# Calculate weighted sum
output = np.dot(inputs, weights) + bias

print("Inputs:", inputs)
print("Weights:", weights)
print("Bias:", bias)
print("Neuron output:", output)
