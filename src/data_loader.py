from datasets import load_dataset
from transformers import DistilBertTokenizer


def prepare_data(model_id="distilbert-base-uncased"):
    """
    Loads a modern Financial News dataset (Parquet format)
    compatible with datasets 3.0+ and Python 3.13.
    """

    print("Downloading Parquet-based financial dataset...")
    # This dataset uses Parquet and doesn't require trust_remote_code
    # It has 3 labels: 0 (Negative), 1 (Positive), 2 (Neutral)
    dataset = load_dataset("zeroshot/twitter-financial-news-sentiment")

    # Rename 'validation' to 'test' to match our trainer setup
    if "validation" in dataset:
        dataset["test"] = dataset.pop("validation")

    tokenizer = DistilBertTokenizer.from_pretrained(model_id)

    def tokenize_function(examples):
        """
        Tokenizes the input. Note: This dataset uses 'text' column
        instead of 'sentence'.
        """
        return tokenizer(examples["text"], padding="max_length", truncation=True)

    print("Tokenizing dataset...")
    tokenized_datasets = dataset.map(tokenize_function, batched=True)

    return tokenized_datasets, tokenizer