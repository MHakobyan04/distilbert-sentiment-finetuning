import evaluate
import numpy as np

# Load standard evaluation metrics for classification
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")


def compute_metrics(eval_pred):
    """
    Calculates evaluation metrics based on model predictions.

    Args:
        eval_pred: A tuple containing (predictions, labels)
    Returns:
        A dictionary containing Accuracy and Macro F1 scores.
    """
    logits, labels = eval_pred

    # Convert logits (raw scores) to class predictions by picking the highest score
    predictions = np.argmax(logits, axis=-1)

    # Compute accuracy
    acc = accuracy_metric.compute(predictions=predictions, references=labels)["accuracy"]

    # Compute F1-score (macro average is preferred for multi-class tasks)
    f1 = f1_metric.compute(predictions=predictions, references=labels, average="macro")["f1"]

    return {
        "accuracy": acc,
        "f1": f1
    }