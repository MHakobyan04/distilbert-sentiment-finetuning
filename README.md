# Financial Sentiment Classifier: DistilBERT Fine-Tuning
This project demonstrates fine-tuning a pre-trained DistilBERT model to classify
the sentiment of financial news. By leveraging transfer learning on a specialized
financial dataset, the model identifies whether a piece of news is Positive, Negative, or
Neutral with high precision.

## Key Achievements
* Model Performance: Achieved an Accuracy of 85.5% and an F1-Score of 81.5% after just one epoch of training.
* Hardware Acceleration: Successfully utilized Apple Silicon GPU (MPS) for significantly faster training compared to standard CPU.
* Modern NLP Stack: Developed using Python 3.13, Hugging Face transformers v4.46+, and the latest datasets library with Parquet support.

## Project Structure
* src/data_loader.py: Handles tokenization and loading of the twitter-financial-news-sentiment dataset.
* src/trainer_setup.py: Configures the training loop, hyperparameters, and MPS device acceleration.
* src/evaluator.py: Implements classification metrics including Accuracy and Macro-F1.
* train.py: The main entry point to start the fine-tuning process.
* inference.py: A script to run predictions on custom financial news snippets.

## How it Works
The model was fine-tuned with a learning rate of 2*10^(-5) and a batch size of 16. The training process involved removing the original language modeling head of DistilBERT and replacing it with a custom classification head for 3 labels. The results show strong confidence (often >89%) in predicting market-moving news.

## Interactive Web Interface
The project includes a web-based dashboard that allows users to input financial news and receive instant sentiment predictions. It features:
* Real-time inference using the fine-tuned model.
* Visual confidence bars and probability charts.
* Emoji-based sentiment indicators (🔴 Negative, 🟢 Positive, ⚪ Neutral).

To launch the UI, run:
_streamlit run app_ui.py_

