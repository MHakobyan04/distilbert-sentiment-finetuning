import os
from src.data_loader import prepare_data
from src.evaluator import compute_metrics
from src.trainer_setup import get_trainer


def main():
    """
    Main execution script to fine-tune DistilBERT on financial news sentiment.
    """
    print("Step 1: Preparing data and tokenizer...")
    # Load and tokenize the Financial PhraseBank dataset
    tokenized_datasets, tokenizer = prepare_data()

    print("Step 2: Configuring the Trainer and loading the model...")
    # Initialize the Trainer with our custom metrics and hardware acceleration
    trainer = get_trainer(tokenized_datasets, tokenizer, compute_metrics)

    print("Step 3: Starting Fine-tuning...")
    # This is where the actual training happens
    trainer.train()

    print("Step 4: Training complete! Saving the model...")
    # Define the output path for the fine-tuned model
    output_dir = "./models/final_model"

    # Save the model and the tokenizer so they can be easily loaded for inference
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"Model successfully saved to {output_dir}")


if __name__ == "__main__":
    main()