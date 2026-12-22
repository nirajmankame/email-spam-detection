# Email Spam Detection

An NLP text classification project built with **Python**, **Pandas**, and **NumPy**. Implements tokenization, stopword removal, a custom **TF-IDF vectorizer**, and a **Multinomial Naive Bayes** classifier with Laplace smoothing—no external ML frameworks required.

## Features
- **Text Preprocessing**: Lowercasing, regex tokenization, punctuation stripping, and stopword filtering.
- **TF-IDF Feature Extraction**: Custom smoothed IDF and L2-normalized document vectors.
- **Naive Bayes Classifier**: Stratified train/test split, Laplace smoothing, probability estimates, and evaluation metrics (Accuracy, Precision, Recall, F1, Confusion Matrix).
- **CLI Classifier**: Test any custom email text directly from the terminal.

## Project Structure
```text
email-spam-detection/
├── data/
│   └── spam.csv                # Labeled ham/spam email dataset
├── src/
│   ├── text_preprocessing.py   # Tokenizer, stopwords, TF-IDF vectorizer
│   ├── train.py                # Naive Bayes training & evaluation
│   └── predict.py              # CLI inference script
├── models/                     # Saved model artifacts (generated on training)
└── requirements.txt
```

## Setup & Usage
```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py "Congratulations! Claim your free cash prize now!"
```
