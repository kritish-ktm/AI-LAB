
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from pathlib import Path
import time
import math

# ==========================================
# 1. TRAINING CONFIGURATION
# ==========================================

torch.manual_seed(42)
torch.set_num_threads(4)

device = "cpu"

batch_size = 16
target_steps = 5000
eval_interval = 100
eval_iters = 10
save_interval = 500

base_path = Path(__file__).resolve().parent

dataset_path = base_path / "09_research_dataset.txt"

original_path = base_path / "research_gpt.pth"

progress_path = base_path / "research_gpt_progress.pth"

output_path = base_path / "research_gpt_5000.pth"

graph_path = base_path / "research_gpt_5000_loss.png"

# ==========================================
# 2. LOAD EXISTING CHECKPOINT
# ==========================================

if progress_path.exists():
    checkpoint_path = progress_path
else:
    checkpoint_path = original_path

if not checkpoint_path.exists():
    raise FileNotFoundError(
        "ResearchGPT checkpoint not found."
    )

if not dataset_path.exists():
    raise FileNotFoundError(
        "Research dataset not found."
    )

print("Loading checkpoint:", checkpoint_path.name)

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=True
)

config = checkpoint["config"]

vocab_size = config["vocab_size"]
block_size = config["block_size"]
n_embd = config["n_embd"]
n_head = config["n_head"]
n_layer = config["n_layer"]
dropout = config["dropout"]

start_step = checkpoint["training_steps"]

if start_step > target_steps:
    raise ValueError(
        "Checkpoint exceeds target training steps."
    )

chars = checkpoint["chars"]

print("Previous training steps:", start_step)
print("Target training steps:", target_steps)
print("Additional steps:", target_steps - start_step)

# ==========================================
# 3. LOAD DATASET AND TOKENIZER
# ==========================================

text = dataset_path.read_text(encoding="utf-8")

if sorted(set(text)) != chars:
    raise ValueError(
        "Dataset vocabulary does not match checkpoint."
    )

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

n = int(0.9 * len(data))

train_data = data[:n]
val_data = data[n:]

if min(len(train_data), len(val_data)) <= block_size:
    raise ValueError("Dataset is too small.")

print("Dataset characters:", f"{len(data):,}")
print("Training characters:", f"{len(train_data):,}")
print("Validation characters:", f"{len(val_data):,}")
print("Vocabulary size:", vocab_size)

# ==========================================
# 4. CREATE TRAINING BATCHES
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
# 5. ATTENTION HEAD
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
# 6. MULTI-HEAD ATTENTION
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
# 7. FEEDFORWARD NETWORK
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
# 8. TRANSFORMER BLOCK
# ==========================================

class Block(nn.Module):

    def __init__(self):

        super().__init__()

        self.attention = MultiHeadAttention()
        self.ffwd = FeedForward()

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        x = x + self.attention(self.ln1(x))

        x = x + self.ffwd(self.ln2(x))

        return x

# ==========================================
# 9. RESEARCHGPT ARCHITECTURE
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
            T, device=idx.device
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

# ==========================================
# 10. RESTORE MODEL AND OPTIMIZER
# ==========================================

model = ResearchGPT().to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001
)

optimizer.load_state_dict(
    checkpoint["optimizer_state_dict"]
)

if "rng_state" in checkpoint:
    torch.set_rng_state(checkpoint["rng_state"])

print("\nModel restored successfully.")
print("Optimizer restored successfully.")

print(
    "Learning rate:",
    optimizer.param_groups[0]["lr"]
)

print(
    "Model parameters:",
    f"{sum(p.numel() for p in model.parameters()):,}"
)

# ==========================================
# 11. RESTORE LOSS HISTORY
# ==========================================

train_losses = list(checkpoint["train_losses"])

val_losses = list(checkpoint["val_losses"])

steps = list(
    checkpoint.get(
        "steps",
        range(0, start_step + 1, eval_interval)
    )
)

if not (
    len(steps) == len(train_losses) == len(val_losses)
):
    raise ValueError("Invalid loss history.")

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
# 13. SAVE CHECKPOINT
# ==========================================

def save_checkpoint(path, completed_steps):

    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "chars": chars,
        "config": config,
        "training_steps": completed_steps,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "steps": steps,
        "rng_state": torch.get_rng_state()
    }

    temporary_path = path.with_suffix(".tmp")

    torch.save(state, temporary_path)

    temporary_path.replace(path)

    print(
        f"Checkpoint saved: {path.name}",
        flush=True
    )

# ==========================================
# 14. CONTINUE TRAINING
# ==========================================

print("\n" + "=" * 60)
print("AI LAB - RESEARCHGPT CONTINUED TRAINING")
print("=" * 60)

start_time = time.perf_counter()

model.train()

try:

    for step in range(start_step, target_steps):

        X, Y = get_batch("train")

        logits, loss = model(X, Y)

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                "Training loss is not finite."
            )

        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        completed_steps = step + 1

        if (
            completed_steps % eval_interval == 0
            or completed_steps == target_steps
        ):

            losses = estimate_loss()

            steps.append(completed_steps)

            train_losses.append(losses["train"])

            val_losses.append(losses["val"])

            elapsed = time.perf_counter() - start_time

            perplexity = math.exp(losses["val"])

            print(
                f"Step {completed_steps}/{target_steps} | "
                f"Train: {losses['train']:.4f} | "
                f"Val: {losses['val']:.4f} | "
                f"PPL: {perplexity:.2f} | "
                f"Time: {elapsed:.1f}s",
                flush=True
            )

        if completed_steps % save_interval == 0:

            save_checkpoint(
                progress_path,
                completed_steps
            )

except KeyboardInterrupt:

    print("\nTraining interrupted.")

    print(
        "Run this script again to resume from "
        "the latest saved checkpoint."
    )

    raise SystemExit(0)

# ==========================================
# 15. SAVE FINAL MODEL
# ==========================================

save_checkpoint(
    output_path,
    target_steps
)

if progress_path.exists():
    progress_path.unlink()

elapsed = time.perf_counter() - start_time

print("\n" + "=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

print("Total training steps:", target_steps)

print(
    f"Final training loss: {train_losses[-1]:.4f}"
)

print(
    f"Final validation loss: {val_losses[-1]:.4f}"
)

print(
    f"Validation perplexity: "
    f"{math.exp(val_losses[-1]):.2f}"
)

print(f"Training time: {elapsed / 60:.2f} minutes")

# ==========================================
# 16. PLOT COMPLETE LEARNING HISTORY
# ==========================================

plt.figure(figsize=(11, 6))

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

plt.axvline(
    x=1000,
    color="red",
    linestyle="--",
    label="Original checkpoint"
)

plt.xlabel("Training iterations")
plt.ylabel("Cross-entropy loss")

plt.title(
    "AI Lab - ResearchGPT Continued Training"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(graph_path, dpi=150)

print("Graph saved:", graph_path.name)

plt.show()
