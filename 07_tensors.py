
import torch
import numpy as np

# 1. Create tensors
scalar = torch.tensor(5)

vector = torch.tensor([1, 2, 3])

matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

tensor_3d = torch.rand(3, 2, 2)

# 2. Inspect tensor properties
print("Scalar:", scalar)
print("Scalar dimensions:", scalar.ndim)

print("\nVector:", vector)
print("Vector shape:", vector.shape)

print("\nMatrix:", matrix)
print("Matrix shape:", matrix.shape)

print("\n3D tensor:", tensor_3d)
print("3D tensor shape:", tensor_3d.shape)

# 3. Create special tensors
print("\nZeros:")
print(torch.zeros(2, 3))

print("\nOnes:")
print(torch.ones(2, 3))

print("\nRandom values:")
print(torch.rand(2, 3))

# 4. Tensor operations
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

print("\nAddition:", a + b)
print("Multiplication:", a * b)
print("Dot product:", torch.dot(a, b))

# 5. Matrix multiplication
A = torch.tensor([
    [1.0, 2.0],
    [3.0, 4.0]
])

B = torch.tensor([
    [5.0, 6.0],
    [7.0, 8.0]
])

print("\nMatrix multiplication:")
print(A @ B)

# 6. NumPy to PyTorch
numpy_array = np.array([10.0, 20.0, 30.0])

tensor = torch.from_numpy(numpy_array)

print("\nNumPy to PyTorch:", tensor)
print("PyTorch to NumPy:", tensor.numpy())

# 7. Device information
print("\nTensor device:", tensor.device)
print("Tensor data type:", tensor.dtype)

print("\nPyTorch tensors working successfully!")
