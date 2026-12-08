
from transformers import AutoTokenizer

# 1. Select the pretrained model
model_name = "distilbert/distilgpt2"

# 2. Load the tokenizer
print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(model_name)

# 3. Example multilingual text
text = """Artificial intelligence
I live in Denmark.
Jeg lærer kunstig intelligens.
नमस्ते
ChatGPT is a language model.
नमस्ते, मेरो नाम कृतिश हो।"""

# 4. Convert text into tokens
tokens = tokenizer.tokenize(text)

# 5. Convert text into token IDs
token_ids = tokenizer.encode(text)

# 6. Convert IDs back into text
decoded_text = tokenizer.decode(token_ids)

# 7. Display results
print("\nOriginal text:")
print(text)

print("\nTokens:", tokens)
print("\nToken IDs:", token_ids)
print("\nDecoded text:", decoded_text)

print("\nVocabulary size:", tokenizer.vocab_size)
print("Number of tokens:", len(token_ids))

# 8. Examine individual tokens
print("\nIndividual tokens:")

for token_id in token_ids:
    token_text = tokenizer.decode([token_id])

    print(
        f"ID: {token_id:6d} "
        f"| Text: {repr(token_text)}"
    )

# 9. Interactive tokenizer
print("\nAI Lab - Interactive Tokenizer")
print("Type q to quit.")

while True:

    text = input("\nEnter text to tokenize: ")

    if text.strip().lower() == "q":
        break

    if not text.strip():
        continue

    ids = tokenizer.encode(text)

    print("\nTokens:", tokenizer.tokenize(text))
    print("Token IDs:", ids)
    print("Character count:", len(text))
    print("Word count:", len(text.split()))
    print("Token count:", len(ids))
    print("Decoded:", tokenizer.decode(ids))

print("\nTokenizer session ended.")
