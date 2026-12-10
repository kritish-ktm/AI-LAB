"""Train and sample a small ResearchGPT model using the Lesson 10 tokenizer."""

import argparse
import codecs
from importlib import import_module
from io import BytesIO
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


# The numbered lesson filename cannot appear in a standard import statement.
BytePairTokenizer = import_module("10_bpe_tokenizer").BytePairTokenizer
DATASET = Path(__file__).with_name("09_research_dataset.txt")
CHECKPOINT = Path(__file__).with_name("research_gpt_v2.pth")
CHECKPOINT_VERSION = 1
BATCH_SIZE = 16


class TransformerBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.projection = nn.Linear(width, width)
        self.feed_forward_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, positions, width = x.shape
        qkv = self.qkv(self.attention_norm(x))
        qkv = qkv.reshape(batch, positions, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind()
        attention = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        attention = attention.transpose(1, 2).reshape(batch, positions, width)
        x = x + self.projection(attention)
        return x + self.feed_forward(self.feed_forward_norm(x))


class ResearchGPTv2(nn.Module):
    def __init__(self, vocab_size: int, context: int = 64, width: int = 64, heads: int = 4, layers: int = 2) -> None:
        super().__init__()
        self.config = dict(vocab_size=vocab_size, context=context, width=width, heads=heads, layers=layers)
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(context, width)
        self.blocks = nn.Sequential(*(TransformerBlock(width, heads) for _ in range(layers)))
        self.final_norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        return self.output(self.final_norm(self.blocks(x)))


def get_batch(data: torch.Tensor, context: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(len(data) - context, (BATCH_SIZE, 1), generator=generator)
    windows = data[starts + torch.arange(context + 1)]
    # Each input position learns to predict the immediately following token.
    return windows[:, :-1], windows[:, 1:]


def batch_loss(model: ResearchGPTv2, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    inputs, targets = batch
    logits = model(inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


@torch.inference_mode()
def validation_loss(model: ResearchGPTv2, data: torch.Tensor) -> float:
    model.eval()
    # Reuse the same held-out windows each time so the losses can be compared.
    generator = torch.Generator().manual_seed(0)
    losses = [batch_loss(model, get_batch(data, model.config["context"], generator)) for _ in range(8)]
    return torch.stack(losses).mean().item()


def save_checkpoint(path: Path, checkpoint: dict) -> None:
    # Serialize first, then open exclusively so a previous checkpoint is preserved.
    with BytesIO() as buffer:
        torch.save(checkpoint, buffer)
        destination = path.open("xb")
        try:
            with destination:
                destination.write(buffer.getbuffer())
        except OSError:
            path.unlink(missing_ok=True)
            raise


def train(args: argparse.Namespace) -> None:
    if args.checkpoint.exists():
        raise FileExistsError(f"Checkpoint already exists. Choose a new --checkpoint path: {args.checkpoint}")
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    with DATASET.open(encoding="utf-8") as dataset:
        text = dataset.read(args.train_chars)

    split = len(text) * 9 // 10
    training_text, validation_text = text[:split], text[split:]
    tokenizer = BytePairTokenizer.train(training_text[:40_000], num_merges=128)
    training_ids = torch.tensor(tokenizer.encode(training_text), dtype=torch.long)
    validation_ids = torch.tensor(tokenizer.encode(validation_text), dtype=torch.long)
    model = ResearchGPTv2(len(tokenizer.vocab))
    context = model.config["context"]
    if min(len(training_ids), len(validation_ids)) <= context:
        raise ValueError(f"Both splits need more than {context} tokens. Increase --train-chars.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    initial_loss = validation_loss(model, validation_ids)
    print(f"Vocabulary: {len(tokenizer.vocab)} | Training tokens: {len(training_ids):,} | Validation tokens: {len(validation_ids):,}", flush=True)
    print(f"Step 0 | validation loss {initial_loss:.4f}", flush=True)
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = batch_loss(model, get_batch(training_ids, context, generator))
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 50 == 0 or step == args.steps:
            final_loss = validation_loss(model, validation_ids)
            print(f"Step {step} | batch loss {loss.item():.4f} | validation loss {final_loss:.4f}", flush=True)

    save_checkpoint(args.checkpoint, {
        "format_version": CHECKPOINT_VERSION,
        "config": model.config,
        "tokenizer_merges": tokenizer.merges,
        "model_state_dict": model.state_dict(),
        "training_steps": args.steps,
        "training_seed": args.seed,
        "initial_validation_loss": initial_loss,
        "validation_loss": final_loss,
    })
    print(f"Saved {args.checkpoint.resolve()}")


@torch.inference_mode()
def generate(args: argparse.Namespace) -> None:
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError("Expected a ResearchGPT v2 checkpoint.")
    tokenizer = BytePairTokenizer(checkpoint["tokenizer_merges"])
    if len(tokenizer.vocab) != checkpoint["config"]["vocab_size"]:
        raise ValueError("Checkpoint vocabulary does not match the model.")
    model = ResearchGPTv2(**checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    context = model.config["context"]
    ids = torch.tensor([tokenizer.encode(args.prompt)[-context:]])
    generator = torch.Generator().manual_seed(args.seed)
    # A token may end inside a UTF-8 character, so keep incomplete bytes until the next token.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    print(args.prompt, end="", flush=True)
    for _ in range(args.tokens):
        logits = model(ids)[:, -1, :] / args.temperature
        if args.top_k:
            values, candidates = logits.topk(min(args.top_k, logits.size(-1)))
        else:
            values, candidates = logits, torch.arange(logits.size(-1)).unsqueeze(0)
        choice = torch.multinomial(values.softmax(dim=-1), 1, generator=generator)
        next_id = candidates.gather(1, choice)
        ids = torch.cat((ids, next_id), dim=1)[:, -context:]
        print(decoder.decode(tokenizer.vocab[next_id.item()]), end="", flush=True)
    print(decoder.decode(b"", final=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--steps", type=int, default=300)
    training.add_argument("--train-chars", type=int, default=100_000, help="characters to read before the train/validation split")
    generation = commands.add_parser("generate")
    generation.add_argument("--prompt", default="We propose a ")
    generation.add_argument("--tokens", type=int, default=60)
    generation.add_argument("--temperature", type=float, default=0.8)
    generation.add_argument("--top-k", type=int, default=20, help="0 samples from all tokens, 1 is greedy")
    for command in (training, generation):
        command.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
        command.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be between 0 and 2**63 - 1")
    torch.set_num_threads(4)
    try:
        if args.command == "train":
            if args.steps < 1 or args.train_chars < 1:
                parser.error("--steps and --train-chars must be positive")
            train(args)
        else:
            if not args.prompt or args.tokens < 1 or args.top_k < 0 or not math.isfinite(args.temperature) or args.temperature <= 0:
                parser.error("Provide a prompt, positive --tokens and --temperature, and nonnegative --top-k")
            generate(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
