import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizers import Tokenizer


# ==========================================
# 1. Environment and file paths
# ==========================================

torch.set_num_threads(4)

device = torch.device("cpu")

base_path = Path(__file__).resolve().parent

model_path = base_path / "research_gpt_v3.pth"

tokenizer_path = base_path / "research_tokenizer_v3.json"


if not model_path.exists():
    raise FileNotFoundError(
        f"Model not found: {model_path}"
    )

if not tokenizer_path.exists():
    raise FileNotFoundError(
        f"Tokenizer not found: {tokenizer_path}"
    )


# ==========================================
# 2. Load checkpoint and tokenizer
# ==========================================

print("Loading ResearchGPT v3...")

checkpoint = torch.load(
    model_path,
    map_location=device,
    weights_only=True
)

config = checkpoint["config"]

tokenizer = Tokenizer.from_file(
    str(tokenizer_path)
)

vocab_size = config["vocab_size"]
block_size = config["block_size"]
n_embd = config["n_embd"]
n_head = config["n_head"]
n_layer = config["n_layer"]
dropout = config["dropout"]

if tokenizer.get_vocab_size() != vocab_size:
    raise ValueError(
        "Tokenizer vocabulary does not match model."
    )


# ==========================================
# 3. Causal self-attention
# ==========================================

class CausalSelfAttention(nn.Module):

    def __init__(self):
        super().__init__()

        assert n_embd % n_head == 0

        self.n_head = n_head
        self.head_size = n_embd // n_head

        self.qkv = nn.Linear(
            n_embd,
            3 * n_embd
        )

        self.proj = nn.Linear(
            n_embd,
            n_embd
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, T, C = x.shape

        q, k, v = self.qkv(x).split(C, dim=2)

        q = q.view(
            B, T, self.n_head, self.head_size
        ).transpose(1, 2)

        k = k.view(
            B, T, self.n_head, self.head_size
        ).transpose(1, 2)

        v = v.view(
            B, T, self.n_head, self.head_size
        ).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            is_causal=True,
            dropout_p=0.0
        )

        y = y.transpose(1, 2).contiguous()

        y = y.view(B, T, C)

        return self.dropout(self.proj(y))


# ==========================================
# 4. Feed-forward network
# ==========================================

class FeedForward(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(
                n_embd,
                4 * n_embd
            ),

            nn.GELU(),

            nn.Linear(
                4 * n_embd,
                n_embd
            ),

            nn.Dropout(dropout)
        )

    def forward(self, x):

        return self.net(x)


# ==========================================
# 5. Transformer block
# ==========================================

class TransformerBlock(nn.Module):

    def __init__(self):
        super().__init__()

        self.ln1 = nn.LayerNorm(n_embd)

        self.ln2 = nn.LayerNorm(n_embd)

        self.attention = CausalSelfAttention()

        self.ffwd = FeedForward()

    def forward(self, x):

        x = x + self.attention(self.ln1(x))

        x = x + self.ffwd(self.ln2(x))

        return x


# ==========================================
# 6. ResearchGPT architecture
# ==========================================

class ResearchGPT(nn.Module):

    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            n_embd
        )

        self.position_embedding = nn.Embedding(
            block_size,
            n_embd
        )

        self.blocks = nn.Sequential(*[
            TransformerBlock()
            for _ in range(n_layer)
        ])

        self.ln_f = nn.LayerNorm(n_embd)

        self.lm_head = nn.Linear(
            n_embd,
            vocab_size
        )

    def forward(self, idx):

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

        return logits


# ==========================================
# 7. Restore trained weights
# ==========================================

model = ResearchGPT().to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

parameters = sum(
    p.numel()
    for p in model.parameters()
)

print("\nResearchGPT v3 loaded successfully.")

print("Device:", device)
print(f"Parameters: {parameters:,}")
print("Vocabulary:", vocab_size)
print("Context length:", block_size)
print("Embedding dimensions:", n_embd)
print("Attention heads:", n_head)
print("Transformer blocks:", n_layer)

print(
    "Training steps:",
    checkpoint.get("training_steps", "Unknown")
)

val_loss = checkpoint.get("best_val_loss")

if val_loss is not None:

    print(f"Validation loss: {val_loss:.4f}")

    print(f"Perplexity: {math.exp(val_loss):.2f}")


# ==========================================
# 8. Generation settings
# ==========================================

settings = {
    "temperature": 0.7,
    "top_k": 40,
    "top_p": 0.9,
    "max_new_tokens": 150,
    "seed": 42
}


# ==========================================
# 9. Next-token sampling
# ==========================================

def sample_next_token(logits, generator):

    temperature = settings["temperature"]

    top_k = settings["top_k"]

    top_p = settings["top_p"]

    logits = logits / temperature

    if top_k == 1:

        return torch.argmax(
            logits,
            dim=-1,
            keepdim=True
        )

    if top_k > 0:

        k = min(top_k, logits.size(-1))

        values, _ = torch.topk(logits, k)

        logits = logits.masked_fill(
            logits < values[:, [-1]],
            float("-inf")
        )

    if top_p < 1.0:

        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True
        )

        sorted_probs = F.softmax(
            sorted_logits,
            dim=-1
        )

        cumulative_probs = torch.cumsum(
            sorted_probs,
            dim=-1
        )

        remove = cumulative_probs > top_p

        remove[:, 1:] = remove[:, :-1].clone()

        remove[:, 0] = False

        sorted_logits = sorted_logits.masked_fill(
            remove,
            float("-inf")
        )

        logits = torch.full_like(
            logits,
            float("-inf")
        ).scatter(
            1,
            sorted_indices,
            sorted_logits
        )

    probabilities = F.softmax(
        logits,
        dim=-1
    )

    return torch.multinomial(
        probabilities,
        num_samples=1,
        generator=generator
    )


# ==========================================
# 10. Generate research text
# ==========================================

@torch.inference_mode()
def generate_text(prompt):

    ids = tokenizer.encode(prompt).ids

    if not ids:

        print("Please enter a valid prompt.")

        return

    generator = torch.Generator(device="cpu")

    generator.manual_seed(settings["seed"])

    idx = torch.tensor(
        [ids],
        dtype=torch.long,
        device=device
    )

    start_time = time.perf_counter()

    generated_count = 0

    eos_id = tokenizer.token_to_id("<eos>")

    for _ in range(settings["max_new_tokens"]):

        idx_cond = idx[:, -block_size:]

        logits = model(idx_cond)

        logits = logits[:, -1, :]

        next_token = sample_next_token(
            logits,
            generator
        )

        idx = torch.cat(
            (idx, next_token),
            dim=1
        )

        generated_count += 1

        if next_token.item() == eos_id:
            break

    result = tokenizer.decode(
        idx[0].tolist()
    )

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 65)

    print(result)

    print("=" * 65)

    print("Generated tokens:", generated_count)

    print(f"Generation time: {elapsed:.2f}s")

    print(
        f"Tokens per second: "
        f"{generated_count / max(elapsed, 1e-9):.2f}"
    )


# ==========================================
# 11. Change generation settings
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

        top_p = float(
            input("Top-p (0.01-1.0): ")
        )

        length = int(
            input("Output tokens (1-1000): ")
        )

        seed = int(
            input("Random seed: ")
        )

        if not (
            0.1 <= temperature <= 2.0
            and top_k >= 0
            and 0.01 <= top_p <= 1.0
            and 1 <= length <= 1000
            and 0 <= seed < 2**63
        ):

            raise ValueError()

        settings.update({
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "max_new_tokens": length,
            "seed": seed
        })

        print("Settings updated.")

    except ValueError:

        print("Invalid input. Settings unchanged.")


# ==========================================
# 12. Interactive interface
# ==========================================

print("\n" + "=" * 65)

print("AI LAB - RESEARCHGPT V3")

print("=" * 65)

print("Enter a research prompt.")

print("Type 'settings' to change generation settings.")

print("Type 'q' to quit.")


while True:

    prompt = input("\nResearch prompt: ")

    if prompt.strip().lower() == "q":
        break

    if prompt.strip().lower() == "settings":

        change_settings()

        continue

    if not prompt.strip():
        continue

    generate_text(prompt)


print("\nResearchGPT session ended.")