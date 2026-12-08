
import torch
import torch.nn as nn
from pathlib import Path

# 1. Recreate the model architecture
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

# 2. Locate the saved model
model_path = (
    Path(__file__).resolve().parent
    / "xor_pytorch.pth"
)

if not model_path.exists():
    print("Model file not found.")
    print("Run 07_pytorch_xor.py first.")
    raise SystemExit(1)

# 3. Load trained parameters
model = XORNetwork()

model.load_state_dict(
    torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("PyTorch model loaded successfully!")

# 4. Prediction function
def predict(x1, x2):

    X = torch.tensor(
        [[x1, x2]],
        dtype=torch.float32
    )

    with torch.no_grad():

        logits = model(X)

        probability = torch.sigmoid(
            logits
        ).item()

    prediction = int(probability >= 0.5)

    return prediction, probability

# 5. Interactive inference
while True:

    user_input = input(
        "\nEnter two binary values "
        "(e.g. 0 1), or q to quit: "
    )

    if user_input.strip().lower() == "q":
        break

    try:

        x1, x2 = map(int, user_input.split())

        if x1 not in (0, 1) or x2 not in (0, 1):
            print("Please enter only 0 or 1.")
            continue

        prediction, probability = predict(x1, x2)

        print("AI prediction:", prediction)

        print(
            f"Probability of class 1: "
            f"{probability:.6f}"
        )

    except ValueError:
        print("Please enter two binary values.")
