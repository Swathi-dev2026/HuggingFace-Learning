from transformers import pipeline

sentiment = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

sentences = [
    "I love learning Python.",
    "This movie was terrible.",
    "Hugging Face is amazing.",
    "I hate programming.",
    "I am excited about my future."
]

results = sentiment(sentences)

for sentence, result in zip(sentences, results):
    print("Sentence:", sentence)
    print("Sentiment:", result["label"])
    print("Confidence:", round(result["score"] * 100, 2), "%")
    print("-" * 40)