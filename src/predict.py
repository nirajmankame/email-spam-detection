"""CLI tool to classify email messages as SPAM or HAM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from text_preprocessing import TfidfVectorizer
from train import MultinomialNaiveBayes

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "spam_nb_model.json"


def classify_message(message: str) -> tuple[str, float]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file not found. Run `python src/train.py` first.")

    payload = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    vectorizer = TfidfVectorizer.from_dict(payload["vectorizer"])
    model = MultinomialNaiveBayes.from_dict(payload["model"])

    X = vectorizer.transform([message])
    probs = model.predict_proba(X)[0]
    pred_idx = int(probs[1] >= 0.5)
    label = "SPAM" if pred_idx == 1 else "HAM"
    return label, float(probs[pred_idx])


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect whether an email message is SPAM or HAM.")
    parser.add_argument("message", type=str, help="Email text to classify")
    args = parser.parse_args()

    label, confidence = classify_message(args.message)
    print(f"Prediction: {label} (confidence: {confidence * 100:.2f}%)")


if __name__ == "__main__":
    main()
