"""Train a Multinomial Naive Bayes email spam classifier with TF-IDF features."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from text_preprocessing import TfidfVectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "spam.csv"
MODEL_PATH = BASE_DIR / "models" / "spam_nb_model.json"


class MultinomialNaiveBayes:
    """Naive Bayes classifier with Laplace smoothing using NumPy."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.class_log_prior_: np.ndarray | None = None
        self.feature_log_prob_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultinomialNaiveBayes":
        n_samples, n_features = X.shape
        self.class_log_prior_ = np.zeros(2, dtype=float)
        self.feature_log_prob_ = np.zeros((2, n_features), dtype=float)

        for cls in (0, 1):
            X_c = X[y == cls]
            self.class_log_prior_[cls] = np.log(len(X_c) / n_samples)
            token_weights = X_c.sum(axis=0) + self.alpha
            total_weight = token_weights.sum()
            self.feature_log_prob_[cls] = np.log(token_weights / total_weight)
        return self

    def predict_log_scores(self, X: np.ndarray) -> np.ndarray:
        return X @ self.feature_log_prob_.T + self.class_log_prior_

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.predict_log_scores(X)
        return np.argmax(scores, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        scores = self.predict_log_scores(X)
        shifted = scores - np.max(scores, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "class_log_prior": self.class_log_prior_.tolist(),
            "feature_log_prob": self.feature_log_prob_.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MultinomialNaiveBayes":
        model = cls(alpha=float(data["alpha"]))
        model.class_log_prior_ = np.array(data["class_log_prior"], dtype=float)
        model.feature_log_prob_ = np.array(data["feature_log_prob"], dtype=float)
        return model


def stratified_split(df: pd.DataFrame, test_ratio: float = 0.25, seed: int = 42):
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []
    for _, group in df.groupby("label"):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        split = int(len(idx) * (1 - test_ratio))
        train_parts.append(df.loc[idx[:split]])
        test_parts.append(df.loc[idx[split:]])
    return (
        pd.concat(train_parts).sample(frac=1, random_state=seed).reset_index(drop=True),
        pd.concat(test_parts).sample(frac=1, random_state=seed).reset_index(drop=True),
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    accuracy = (tp + tn) / len(y_true) if len(y_true) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": {"TP": tp, "TN": tn, "FP": fp, "FN": fn},
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df["target"] = df["label"].map({"ham": 0, "spam": 1})

    train_df, test_df = stratified_split(df, test_ratio=0.25, seed=42)
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(train_df["message"].tolist())
    y_train = train_df["target"].to_numpy(dtype=int)

    X_test = vectorizer.transform(test_df["message"].tolist())
    y_test = test_df["target"].to_numpy(dtype=int)

    model = MultinomialNaiveBayes(alpha=0.5)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = compute_metrics(y_test, y_pred)

    print("=== Email Spam Detection Evaluation ===")
    print(f"Train samples: {len(train_df)} | Test samples: {len(test_df)} | Vocabulary size: {len(vectorizer.vocabulary)}")
    print(f"Accuracy : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {metrics['precision'] * 100:.2f}%")
    print(f"Recall   : {metrics['recall'] * 100:.2f}%")
    print(f"F1 Score : {metrics['f1'] * 100:.2f}%")
    print(f"Confusion Matrix: {metrics['confusion_matrix']}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "vectorizer": vectorizer.to_dict(),
        "model": model.to_dict(),
        "metrics": metrics,
    }
    MODEL_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved model artifact to {MODEL_PATH}")


if __name__ == "__main__":
    main()
