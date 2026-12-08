
import torch
import torch.nn as nn

torch.manual_seed(42)

# Configuration
batch_size = 1
sequence_length = 4
embedding_size = 8
head_size = 4

# Simulated token embeddings
X = torch.randn(
    batch_size,
    sequence_length,
    embedding_size
)

# Learnable projection matrices
query = nn.Linear(
    embedding_size, head_size, bias=False
)

key = nn.Linear(
    embedding_size, head_size, bias=False
)

value = nn.Linear(
    embedding_size, head_size, bias=False
)

# Calculate Query, Key and Value
Q = query(X)
K = key(X)
V = value(X)

# Calculate attention scores
scores = Q @ K.transpose(-2, -1)

# Scale attention scores
scores = scores / (head_size ** 0.5)

# Create causal mask
mask = torch.tril(
    torch.ones(sequence_length, sequence_length)
)

# Block future tokens
scores = scores.masked_fill(
    mask == 0,
    float("-inf")
)

# Convert scores into probabilities
attention_weights = torch.softmax(
    scores,
    dim=-1
)

# Combine values
output = attention_weights @ V

# Display results
print("Input shape:", X.shape)
print("Query shape:", Q.shape)
print("Key shape:", K.shape)
print("Value shape:", V.shape)

print("\nCausal mask:")
print(mask)

print("\nAttention weights:")
print(attention_weights)

print("\nOutput shape:", output.shape)
print("\nAttention output:")
print(output)

print("\nAttention implemented successfully!")
