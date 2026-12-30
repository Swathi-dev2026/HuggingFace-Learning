from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

sentence = "I love learning Python."

tokens = tokenizer.tokenize(sentence)

print("Original Sentence:", sentence)
print("Tokens:", tokens)

token_ids = tokenizer.encode(sentence)

print("Token IDs:", token_ids)