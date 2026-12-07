
import numpy as np

# Input layer
inputs = np.array([2, 3, 4])

# Hidden layer: 3 inputs, 4 neurons
weights_hidden = np.array([
    [0.5,  0.2, -0.3,  0.8],
    [0.3, -0.4,  0.7,  0.1],
    [0.2,  0.6,  0.5, -0.2]
])

bias_hidden = np.array([-1, 0.5, -0.5, 0.2])

# Output layer: 4 inputs, 2 neurons
weights_output = np.array([
    [ 0.4, -0.2],
    [ 0.6,  0.5],
    [-0.3,  0.8],
    [ 0.2,  0.1]
])

bias_output = np.array([0.1, -0.1])

# Activation functions
def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Hidden layer calculation
hidden_z = np.dot(inputs, weights_hidden) + bias_hidden
hidden_output = relu(hidden_z)

# Output layer calculation
output_z = np.dot(hidden_output, weights_output) + bias_output
final_output = sigmoid(output_z)

# Display results
print("Input:", inputs)
print("Hidden weighted sum:", hidden_z)
print("Hidden activation:", hidden_output)
print("Output weighted sum:", output_z)
print("Final output:", final_output)
total_parameters = (
    weights_hidden.size
    + bias_hidden.size
    + weights_output.size
    + bias_output.size
)

print("Total parameters:", total_parameters)