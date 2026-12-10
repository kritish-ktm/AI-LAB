"""Train a small byte-level BPE tokenizer from scratch on arXiv text."""

import argparse
from collections import Counter
from itertools import pairwise
from pathlib import Path


BYTE_VOCAB_SIZE = 256
DATASET = Path(__file__).with_name("09_research_dataset.txt")
DEFAULT_EXAMPLE = "We propose a Transformer model for scientific text. α, København, नमस्ते."


def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace non-overlapping occurrences of one pair from left to right."""
    merged = []
    index = 0
    while index < len(ids):
        if index + 1 < len(ids) and ids[index] == pair[0] and ids[index + 1] == pair[1]:
            merged.append(new_id)
            index += 2
        else:
            merged.append(ids[index])
            index += 1
    return merged


class BytePairTokenizer:
    def __init__(self, merges: list[tuple[int, int]]) -> None:
        self.merges = tuple(merges)
        self.vocab = [bytes([byte]) for byte in range(BYTE_VOCAB_SIZE)]
        for left, right in self.merges:
            self.vocab.append(self.vocab[left] + self.vocab[right])

    @classmethod
    def train(cls, text: str, num_merges: int) -> "BytePairTokenizer":
        if num_merges < 0:
            raise ValueError("The number of merges must be nonnegative.")

        ids = list(text.encode("utf-8"))
        merges = []
        for new_id in range(BYTE_VOCAB_SIZE, BYTE_VOCAB_SIZE + num_merges):
            counts = Counter(pairwise(ids))
            if not counts:
                break

            # Start with the highest frequency. Break ties by the pair's IDs.
            pair = min(counts, key=lambda pair: (-counts[pair], pair))
            if counts[pair] < 2:
                break

            merges.append(pair)
            ids = merge_pair(ids, pair, new_id)
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        # Replay the learned rules in training order on the new text.
        for new_id, pair in enumerate(self.merges, start=BYTE_VOCAB_SIZE):
            ids = merge_pair(ids, pair, new_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        if any(not 0 <= token_id < len(self.vocab) for token_id in ids):
            raise ValueError("Token ID is outside the vocabulary.")
        # A token can contain only part of a UTF-8 character.
        return b"".join(self.vocab[token_id] for token_id in ids).decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merges", type=int, default=128, help="maximum number of merges")
    parser.add_argument("--train-chars", type=int, default=40_000, help="characters to read from the dataset")
    parser.add_argument("--text", default=DEFAULT_EXAMPLE, help="text to encode and decode")
    args = parser.parse_args()
    if args.merges < 0 or args.train_chars < 1:
        parser.error("--merges must be nonnegative and --train-chars must be positive")

    try:
        with DATASET.open(encoding="utf-8") as dataset:
            training_text = dataset.read(args.train_chars)
    except OSError as error:
        parser.exit(1, f"Could not read the ResearchGPT dataset: {error}\n")
    if not training_text:
        parser.exit(1, "The ResearchGPT dataset is empty.\n")

    tokenizer = BytePairTokenizer.train(training_text, args.merges)
    ids = tokenizer.encode(args.text)
    print(f"Training sample: {len(training_text):,} characters")
    print(f"Vocabulary: {len(tokenizer.vocab)} tokens ({len(tokenizer.merges)} learned merges)")
    if tokenizer.merges:
        print("\nFirst learned merges:")
        for token_id, (left, right) in enumerate(tokenizer.merges[:8], start=BYTE_VOCAB_SIZE):
            print(f"  {left} + {right} -> {token_id} {tokenizer.vocab[token_id]!r}")

    print(f"\nInput: {args.text}")
    print(f"Characters: {len(args.text)} | UTF-8 bytes: {len(args.text.encode('utf-8'))} | BPE tokens: {len(ids)}")
    print("Token IDs:", ids)
    print("Token bytes:", [tokenizer.vocab[token_id] for token_id in ids])
    print("Decoded:", tokenizer.decode(ids))


if __name__ == "__main__":
    main()
