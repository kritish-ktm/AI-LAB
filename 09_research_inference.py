
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import math
import time

# ==========================================
# 1. CONFIGURATION
# ==========================================

torch.set_num_threads(4)

device = "cpu"

base_path = Path(__file__).resolve().parent

model_files = {
    "1": base_path / "research_gpt.pth",
    "2": base_path / "research_gpt_5000.pth"
}

settings = {
    "temperature": 0.8,
    "top_k": 20,
    "max_new_tokens": 300,
    "seed": 42
}

# ==========================================
# 2. ATTENTION HEAD
# ==========================================

class Head(nn.Module):

    def __init__(self, config):

        super().__init__()

        n_embd = config["n_embd"]
        block_size = config["block_size"]
        head_size = n_embd // config["n_head"]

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

        self.dropout = nn.Dropout(
            config["dropout"]
        )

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
# 3. MULTI-HEAD ATTENTION
# ==========================================

class MultiHeadAttention(nn.Module):

    def __init__(self, config):

        super().__init__()

        n_embd = config["n_embd"]

        self.heads = nn.ModuleList([
            Head(config)
            for _ in range(config["n_head"])
        ])

        self.proj = nn.Linear(
            n_embd, n_embd
        )

        self.dropout = nn.Dropout(
            config["dropout"]
        )

    def forward(self, x):

        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        return self.dropout(self.proj(out))

# ==========================================
# 4. FEEDFORWARD NETWORK
# ==========================================

class FeedForward(nn.Module):

    def __init__(self, config):

        super().__init__()

        n_embd = config["n_embd"]

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(config["dropout"])
        )

    def forward(self, x):

        return self.net(x)

# ==========================================
# 5. TRANSFORMER BLOCK
# ==========================================

class Block(nn.Module):

    def __init__(self, config):

        super().__init__()

        n_embd = config["n_embd"]

        self.attention = MultiHeadAttention(
            config
        )

        self.ffwd = FeedForward(config)

        self.ln1 = nn.LayerNorm(n_embd)

        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        x = x + self.attention(self.ln1(x))

        x = x + self.ffwd(self.ln2(x))

        return x

# ==========================================
# 6. RESEARCHGPT ARCHITECTURE
# ==========================================

class ResearchGPT(nn.Module):

    def __init__(self, config):

        super().__init__()

        self.config = config

        vocab_size = config["vocab_size"]
        n_embd = config["n_embd"]
        block_size = config["block_size"]

        self.token_embedding = nn.Embedding(
            vocab_size, n_embd
        )

        self.position_embedding = nn.Embedding(
            block_size, n_embd
        )

        self.blocks = nn.Sequential(*[
            Block(config)
            for _ in range(config["n_layer"])
        ])

        self.ln_f = nn.LayerNorm(n_embd)

        self.lm_head = nn.Linear(
            n_embd, vocab_size
        )

    def forward(self, idx):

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

        return self.lm_head(x)

# ==========================================
# 7. LOAD CHECKPOINT
# ==========================================

def load_model(path):

    if not path.exists():

        print("Checkpoint not found:", path.name)

        return None

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    config = checkpoint["config"]

    model = ResearchGPT(config).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    chars = checkpoint["chars"]

    stoi = {
        ch: i for i, ch in enumerate(chars)
    }

    itos = {
        i: ch for i, ch in enumerate(chars)
    }

    return {
        "model": model,
        "config": config,
        "checkpoint": checkpoint,
        "stoi": stoi,
        "itos": itos,
        "name": path.name
    }

# ==========================================
# 8. MODEL INFORMATION
# ==========================================

def show_model_info(bundle):

    checkpoint = bundle["checkpoint"]
    config = bundle["config"]

    train_loss = checkpoint["train_losses"][-1]
    val_loss = checkpoint["val_losses"][-1]

    parameters = sum(
        p.numel()
        for p in bundle["model"].parameters()
    )

    print("\n" + "=" * 60)

    print("RESEARCHGPT MODEL INFORMATION")

    print("=" * 60)

    print("Checkpoint:", bundle["name"])

    print(
        "Training steps:",
        checkpoint["training_steps"]
    )

    print("Parameters:", f"{parameters:,}")

    print("Vocabulary size:", config["vocab_size"])

    print("Context length:", config["block_size"])

    print("Attention heads:", config["n_head"])

    print("Transformer blocks:", config["n_layer"])

    print(f"Training loss: {train_loss:.4f}")

    print(f"Validation loss: {val_loss:.4f}")

    print(
        f"Validation perplexity: "
        f"{math.exp(val_loss):.2f}"
    )

# ==========================================
# 9. GENERATE TEXT
# ==========================================

@torch.inference_mode()
def generate_text(bundle, prompt):

    model = bundle["model"]
    config = bundle["config"]
    stoi = bundle["stoi"]
    itos = bundle["itos"]

    unknown = sorted(set(prompt) - set(stoi))

    if unknown:

        print("Unsupported characters:", unknown)

        return

    if not prompt.strip():

        return

    temperature = settings["temperature"]
    top_k = settings["top_k"]
    max_new_tokens = settings["max_new_tokens"]

    generator = torch.Generator(device=device)

    generator.manual_seed(settings["seed"])

    idx = torch.tensor(
        [[stoi[ch] for ch in prompt]],
        dtype=torch.long,
        device=device
    )

    start_time = time.perf_counter()

    print("\n" + "-" * 60)

    print(prompt, end="", flush=True)

    for _ in range(max_new_tokens):

        # Keep the latest context window

        idx_cond = idx[
            :, -config["block_size"]:
        ]

        # Predict next character

        logits = model(idx_cond)

        logits = logits[:, -1, :]

        logits = logits / temperature

        if top_k == 1:

            # Greedy decoding

            idx_next = torch.argmax(
                logits,
                dim=-1,
                keepdim=True
            )

        else:

            # Top-k filtering

            if top_k > 0:

                k = min(
                    top_k,
                    logits.size(-1)
                )

                values, _ = torch.topk(
                    logits, k
                )

                logits = logits.masked_fill(
                    logits < values[:, [-1]],
                    float("-inf")
                )

            probabilities = F.softmax(
                logits, dim=-1
            )

            idx_next = torch.multinomial(
                probabilities,
                num_samples=1,
                generator=generator
            )

        idx = torch.cat(
            (idx, idx_next),
            dim=1
        )

        character = itos[idx_next.item()]

        print(
            character,
            end="",
            flush=True
        )

    elapsed = time.perf_counter() - start_time

    print("\n" + "-" * 60)

    print("Generated characters:", max_new_tokens)

    print(f"Generation time: {elapsed:.2f}s")

    print(
        f"Characters per second: "
        f"{max_new_tokens / max(elapsed, 1e-9):.2f}"
    )

# ==========================================
# 10. CHANGE SETTINGS
# ==========================================

def change_settings():

    print("\nCurrent settings:")

    for key, value in settings.items():

        print(f"{key}: {value}")

    try:

        temperature = float(
            input("Temperature (0.1-2.0): ")
        )

        top_k = int(
            input("Top-k (0 disables): ")
        )

        length = int(
            input("Output characters (1-2000): ")
        )

        seed = int(
            input("Random seed (e.g. 42): ")
        )

        if not 0.1 <= temperature <= 2.0:
            raise ValueError()

        if top_k < 0:
            raise ValueError()

        if not 1 <= length <= 2000:
            raise ValueError()

        if not 0 <= seed < 2**63:
            raise ValueError()

        settings.update({
            "temperature": temperature,
            "top_k": top_k,
            "max_new_tokens": length,
            "seed": seed
        })

        print("Settings updated.")

    except ValueError:

        print(
            "Invalid input. Previous settings kept."
        )

# ==========================================
# 11. COMPARE BOTH MODELS
# ==========================================

def compare_models():

    prompt = input("\nComparison prompt: ")

    if not prompt.strip():

        return

    for choice in ["1", "2"]:

        bundle = load_model(model_files[choice])

        if bundle is None:

            continue

        show_model_info(bundle)

        generate_text(bundle, prompt)

# ==========================================
# 12. MAIN MENU
# ==========================================

while True:

    print("\n" + "=" * 60)

    print("AI LAB - RESEARCHGPT")

    print("=" * 60)

    print("1. ResearchGPT - 1,000 steps")

    print("2. ResearchGPT - 5,000 steps")

    print("3. Compare both models")

    print("4. Generation settings")

    print("q. Quit")

    choice = input("\nSelect option: ").strip()

    if choice.lower() == "q":

        break

    if choice == "4":

        change_settings()

        continue

    if choice == "3":

        compare_models()

        continue

    if choice not in model_files:

        print("Invalid option.")

        continue

    bundle = load_model(model_files[choice])

    if bundle is None:

        continue

    show_model_info(bundle)

    print("\nType 'back' to return to menu.")

    print("Type 'settings' to change settings.")

    while True:

        prompt = input("\nResearch prompt: ")

        if prompt.strip().lower() == "back":

            break

        if prompt.strip().lower() == "settings":

            change_settings()

            continue

        generate_text(bundle, prompt)

print("\nResearchGPT session ended.")
