
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from pathlib import Path
import time

# ==========================================
# 1. CONFIGURATION
# ==========================================

torch.manual_seed(42)
torch.set_num_threads(4)

device = "cpu"

batch_size = 16
block_size = 64
max_iters = 1000
eval_interval = 100
eval_iters = 10

learning_rate = 0.001

n_embd = 64
n_head = 4
n_layer = 2
dropout = 0.1

base_path = Path(__file__).resolve().parent

dataset_path = base_path / "09_research_dataset.txt"
model_path = base_path / "research_gpt.pth"

# ==========================================
# 2. LOAD RESEARCH DATASET
# ==========================================

if not dataset_path.exists():
    print("Research dataset not found.")
    print("Run 09_prepare_research_dataset.py first.")
    raise SystemExit(1)

text = dataset_path.read_text(encoding="utf-8")

print("=" * 60)
print("AI LAB - RESEARCHGPT V1")
print("=" * 60)

print("Device:", device)
print("Dataset characters:", f"{len(text):,}")
print("Dataset words:", f"{len(text.split()):,}")

# ==========================================
# 3. CHARACTER-LEVEL TOKENIZER
# ==========================================

chars = sorted(set(text))
vocab_size = len(chars)

stoi = {
    ch: i for i, ch in enumerate(chars)
}

itos = {
    i: ch for i, ch in enumerate(chars)
}

def encode(text):
    return [stoi[ch] for ch in text]

def decode(ids):
    return "".join(itos[i] for i in ids)

data = torch.tensor(
    encode(text),
    dtype=torch.long
)

print("Vocabulary size:", vocab_size)

# ==========================================
# 4. TRAINING AND VALIDATION SPLIT
# ==========================================

n = int(0.9 * len(data))

train_data = data[:n]
val_data = data[n:]

if min(len(train_data), len(val_data)) <= block_size:
    raise ValueError("Dataset is too small.")

print("Training tokens:", f"{len(train_data):,}")
print("Validation tokens:", f"{len(val_data):,}")

# ==========================================
# 5. CREATE TRAINING BATCHES
# ==========================================

def get_batch(split):

    source = (
        train_data
        if split == "train"
        else val_data
    )

    ix = torch.randint(
        len(source) - block_size,
        (batch_size,)
    )

    x = torch.stack([
        source[i:i + block_size]
        for i in ix
    ])

    y = torch.stack([
        source[i + 1:i + block_size + 1]
        for i in ix
    ])

    return x.to(device), y.to(device)

# ==========================================
# 6. SINGLE ATTENTION HEAD
# ==========================================

class Head(nn.Module):

    def __init__(self, head_size):

        super().__init__()

        self.key = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.query = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.value = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.register_buffer(
            "tril",
            torch.tril(
                torch.ones(block_size, block_size)
            )
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        weights = (
            q @ k.transpose(-2, -1)
        ) * (k.size(-1) ** -0.5)

        weights = weights.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = F.softmax(weights, dim=-1)

        weights = self.dropout(weights)

        return weights @ v

# ==========================================
# 7. MULTI-HEAD ATTENTION
# ==========================================

class MultiHeadAttention(nn.Module):

    def __init__(self):

        super().__init__()

        head_size = n_embd // n_head

        self.heads = nn.ModuleList([
            Head(head_size)
            for _ in range(n_head)
        ])

        self.proj = nn.Linear(n_embd, n_embd)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        return self.dropout(self.proj(out))

# ==========================================
# 8. FEEDFORWARD NEURAL NETWORK
# ==========================================

class FeedForward(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(n_embd, 4 * n_embd),

            nn.GELU(),

            nn.Linear(4 * n_embd, n_embd),

            nn.Dropout(dropout)
        )

    def forward(self, x):

        return self.net(x)

# ==========================================
# 9. TRANSFORMER BLOCK
# ==========================================

class Block(nn.Module):

    def __init__(self):

        super().__init__()

        self.attention = MultiHeadAttention()

        self.ffwd = FeedForward()

        self.ln1 = nn.LayerNorm(n_embd)

        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        # Attention and residual connection
        x = x + self.attention(self.ln1(x))

        # Feedforward and residual connection
        x = x + self.ffwd(self.ln2(x))

        return x

# ==========================================
# 10. RESEARCHGPT MODEL
# ==========================================

class ResearchGPT(nn.Module):

    def __init__(self):

        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size, n_embd
        )

        self.position_embedding = nn.Embedding(
            block_size, n_embd
        )

        self.blocks = nn.Sequential(*[
            Block()
            for _ in range(n_layer)
        ])

        self.ln_f = nn.LayerNorm(n_embd)

        self.lm_head = nn.Linear(
            n_embd, vocab_size
        )

    def forward(self, idx, targets=None):

        B, T = idx.shape

        token_emb = self.token_embedding(idx)

        positions = torch.arange(
            T,
            device=idx.device
        )

        position_emb = self.position_embedding(
            positions
        )

        x = token_emb + position_emb

        x = self.blocks(x)

        x = self.ln_f(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            loss = F.cross_entropy(
                logits.reshape(B * T, C),
                targets.reshape(B * T)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens=300,
        temperature=0.8
    ):

        if temperature <= 0:
            raise ValueError(
                "Temperature must be positive."
            )

        for _ in range(max_new_tokens):

            idx_cond = idx[:, -block_size:]

            logits, _ = self(idx_cond)

            logits = logits[:, -1, :]

            logits = logits / temperature

            probabilities = F.softmax(
                logits, dim=-1
            )

            idx_next = torch.multinomial(
                probabilities,
                num_samples=1
            )

            idx = torch.cat(
                (idx, idx_next),
                dim=1
            )

        return idx

# ==========================================
# 11. INITIALIZE MODEL AND OPTIMIZER
# ==========================================

model = ResearchGPT().to(device)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("\nModel architecture:")
print(model)

print(
    f"\nTotal parameters: "
    f"{total_parameters:,}"
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)

# ==========================================
# 12. EVALUATE MODEL
# ==========================================

@torch.no_grad()
def estimate_loss():

    results = {}

    model.eval()

    for split in ["train", "val"]:

        losses = []

        for _ in range(eval_iters):

            X, Y = get_batch(split)

            _, loss = model(X, Y)

            losses.append(loss.item())

        results[split] = (
            sum(losses) / len(losses)
        )

    model.train()

    return results

# ==========================================
# 13. TRAINING LOOP
# ==========================================

train_losses = []
val_losses = []
steps = []

start_time = time.time()

print("\nStarting ResearchGPT training...\n")

model.train()

for step in range(max_iters):

    if step % eval_interval == 0:

        losses = estimate_loss()

        train_losses.append(losses["train"])
        val_losses.append(losses["val"])
        steps.append(step)

        elapsed = time.time() - start_time

        print(
            f"Step {step:5d}/{max_iters} | "
            f"Train: {losses['train']:.4f} | "
            f"Val: {losses['val']:.4f} | "
            f"Time: {elapsed:.1f}s",
            flush=True
        )

    X, Y = get_batch("train")

    logits, loss = model(X, Y)

    if not torch.isfinite(loss).item():

        raise RuntimeError(
            "Training diverged. "
            "Check the learning rate."
        )

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()

# Final evaluation

losses = estimate_loss()

steps.append(max_iters)

train_losses.append(losses["train"])
val_losses.append(losses["val"])

elapsed = time.time() - start_time

print(
    f"\nFinal training loss: "
    f"{losses['train']:.4f}"
)

print(
    f"Final validation loss: "
    f"{losses['val']:.4f}"
)

print(
    f"Training time: "
    f"{elapsed / 60:.2f} minutes"
)

print("\nTraining complete!")

# ==========================================
# 14. SAVE MODEL CHECKPOINT
# ==========================================

torch.save({

    "model_state_dict": model.state_dict(),

    "optimizer_state_dict": optimizer.state_dict(),

    "chars": chars,

    "training_steps": max_iters,

    "train_losses": train_losses,

    "val_losses": val_losses,

    "config": {

        "vocab_size": vocab_size,

        "block_size": block_size,

        "n_embd": n_embd,

        "n_head": n_head,

        "n_layer": n_layer,

        "dropout": dropout

    }

}, model_path)

print("\nModel saved successfully!")
print("Model location:", model_path)

# ==========================================
# 15. TEXT GENERATION FUNCTION
# ==========================================

model.eval()

def generate_text(prompt, length=300):

    unknown = sorted(set(prompt) - set(chars))

    if unknown:

        print(
            "Unsupported characters:",
            unknown
        )

        return

    if not prompt:

        return

    context = torch.tensor(
        [encode(prompt)],
        dtype=torch.long,
        device=device
    )

    generated = model.generate(
        context,
        max_new_tokens=length,
        temperature=0.8
    )

    result = decode(generated[0].tolist())

    print("\nResearchGPT output:")
    print("=" * 60)
    print(result)
    print("=" * 60)

# Generate our first scientific text

generate_text(
    "Abstract: In this paper, we propose"
)

# ==========================================
# 16. VISUALIZE TRAINING
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    steps,
    train_losses,
    label="Training loss",
    color="blue"
)

plt.plot(
    steps,
    val_losses,
    label="Validation loss",
    color="green"
)

plt.xlabel("Training step")
plt.ylabel("Cross-entropy loss")

plt.title("AI Lab - ResearchGPT Training")

plt.legend()
plt.grid(True)
plt.tight_layout()

graph_path = base_path / "research_gpt_loss.png"

plt.savefig(graph_path, dpi=150)

print("\nTraining graph saved:", graph_path)

plt.show()

# ==========================================
# 17. INTERACTIVE TEXT GENERATION
# ==========================================

print("\nResearchGPT Interactive Mode")
print("Type q to quit.")

while True:

    prompt = input("\nEnter research prompt: ")

    if prompt.strip().lower() == "q":
        break

    if not prompt.strip():
        continue

    print("\nGenerating scientific text...")

    generate_text(prompt)

print("\nResearchGPT session ended.")
