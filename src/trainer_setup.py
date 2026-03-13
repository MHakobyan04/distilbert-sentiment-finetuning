import torch
from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer


def get_trainer(tokenized_datasets, tokenizer, compute_metrics, model_id="distilbert-base-uncased"):
    """
    Configures the training arguments and initializes the Trainer API.
    Updated for compatibility with transformers v4.46+ and processing_class.
    """

    # Check for hardware acceleration
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Training on Mac GPU (MPS)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Training on NVIDIA GPU (CUDA)")
    else:
        device = torch.device("cpu")
        print("Training on CPU")

    # Load the pre-trained model with a classification head
    # Labels for this dataset: 0 (Negative), 1 (Positive), 2 (Neutral)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=3)
    model.to(device)

    # Define training hyperparameters
    training_args = TrainingArguments(
        output_dir="./models/results",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        # logging_dir removed to avoid deprecation warning
        logging_steps=10,
        report_to="none"
    )

    # Initialize the Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["test"],
        # Renamed tokenizer to processing_class for newer versions
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    return trainer