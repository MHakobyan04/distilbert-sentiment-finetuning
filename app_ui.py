import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Page configuration
st.set_page_config(page_title="Financial Sentiment AI", page_icon="📈")


@st.cache_resource
def load_model():
    # Loading your fine-tuned model from the checkpoint
    model_path = "./models/results/checkpoint-597"
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    return tokenizer, model


st.title("📈 Financial News Sentiment Analyzer")
st.markdown("Fine-tuned DistilBERT model for market sentiment analysis.")

tokenizer, model = load_model()

# User input
user_input = st.text_area("Enter financial news here:", placeholder="e.g., Nvidia stocks reached an all-time high...")

if st.button("Analyze Sentiment"):
    if user_input.strip():
        # Inference logic
        inputs = tokenizer(user_input, return_tensors="pt", padding=True, truncation=True)

        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
            prediction = torch.argmax(outputs.logits, dim=-1).item()

        # Mapping labels
        labels = {0: ("Negative", "🔴"), 1: ("Positive", "🟢"), 2: ("Neutral", "⚪")}
        sentiment, emoji = labels[prediction]
        confidence = probabilities[0][prediction].item()

        # Display results
        st.subheader(f"Result: {emoji} {sentiment}")
        st.progress(confidence)
        st.write(f"**Confidence:** {confidence:.2%}")

        # Extra: Show probability chart
        st.bar_chart({
            "Sentiment": ["Negative", "Positive", "Neutral"],
            "Probability": probabilities[0].tolist()
        })
    else:
        st.warning("Please enter some text first!")