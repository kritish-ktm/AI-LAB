
import numpy as np

# Load the trained model
model = np.load("xor_model.npz")

W1 = model["W1"]
b1 = model["b1"]
W2 = model["W2"]
b2 = model["b2"]

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def predict(x1, x2):
    X = np.array([[x1, x2]])

    hidden = np.tanh(X @ W1 + b1)
    output = sigmoid(hidden @ W2 + b2)

    probability = output.item()
    prediction = int(probability >= 0.5)

    return prediction, probability

# Interactive inference
while True:
    user_input = input(
        "\nEnter two binary values (e.g. 0 1), "
        "or 'q' to quit: "
    )

    if user_input.lower() == "q":
        break

    try:
        x1, x2 = map(int, user_input.split())

        if x1 not in (0, 1) or x2 not in (0, 1):
            print("Please enter only 0 or 1.")
            continue

        prediction, probability = predict(x1, x2)

        print("AI prediction:", prediction)
        print(f"Probability of class 1: {probability:.4f}")

    except ValueError:
        print("Please enter two binary values.")
