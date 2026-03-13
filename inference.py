import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def predict_sentiment(text, model_path="./models/results/checkpoint-597"):
    """
    Loads the fine-tuned model and predicts sentiment for a given financial text.
    Note: checkpoint-597 corresponds to the end of Epoch 1.
    """

    # Load the saved model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    # Prepare the input text
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)

    # Get predictions
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        prediction = torch.argmax(logits, dim=-1).item()

    # Label mapping (based on the dataset we used)
    # 0: Negative, 1: Positive, 2: Neutral
    labels = {0: "Negative", 1: "Positive", 2: "Neutral"}

    return labels[prediction], probabilities[0][prediction].item()


# Test cases
test_news = [
    "Apple reports record-breaking revenue in the fourth quarter.",
    "Stock prices plummeted as the central bank raised interest rates.",
    "The company's performance was in line with market expectations."
]

print("\nTesting Fine-Tuned Financial Sentiment Model:\n" + "=" * 45)
for news in test_news:
    sentiment, confidence = predict_sentiment(news)
    print(f"News: {news}\nResult: {sentiment} ({confidence:.2%} confidence)\n" + "-" * 45)