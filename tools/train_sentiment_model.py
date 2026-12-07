#!/usr/bin/env python3
"""Train the ReelReview HDF5 sentiment classifier from good.txt and bad.txt."""

import argparse
import re
import sys
from pathlib import Path

import h5py
import numpy as np

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

from sentiment_model import (  # noqa: E402
    FEATURE_COUNT,
    MODEL_FORMAT_VERSION,
    H5SentimentModel,
    text_features,
)


DEFAULT_DATA_DIR = REPO_DIR.parent / "zusatz" / "sentiment texte"
DEFAULT_MODEL_PATH = REPO_DIR / "models" / "reelreview_sentiment.h5"


def read_reviews(file_path: Path) -> list[str]:
    contents = file_path.read_text(encoding="utf-8-sig")
    return [review.strip() for review in re.split(r"\n\s*---\s*\n", contents) if review.strip()]


def load_training_data(data_dir: Path) -> tuple[list[str], np.ndarray, dict]:
    positive_reviews = read_reviews(data_dir / "good.txt")
    negative_reviews = read_reviews(data_dir / "bad.txt")

    reviews: list[str] = []
    labels: list[int] = []
    seen: set[str] = set()
    source_counts = {"positive": 0, "negative": 0}

    for label, name, source_reviews in (
        (1, "positive", positive_reviews),
        (0, "negative", negative_reviews),
    ):
        for review in source_reviews:
            normalized_review = " ".join(review.casefold().split())
            if normalized_review in seen:
                continue
            seen.add(normalized_review)
            reviews.append(review)
            labels.append(label)
            source_counts[name] += 1

    if not source_counts["positive"] or not source_counts["negative"]:
        raise ValueError("Both good.txt and bad.txt must contain at least one review.")

    return reviews, np.asarray(labels, dtype=np.float32), source_counts


def fit_logistic_regression(
    features: np.ndarray,
    labels: np.ndarray,
    epochs: int = 1200,
    learning_rate: float = 0.12,
    regularization: float = 0.04,
) -> tuple[np.ndarray, float]:
    weights = np.zeros(features.shape[1], dtype=np.float32)
    bias = 0.0
    example_count = features.shape[0]

    for _ in range(epochs):
        logits = np.clip(features @ weights + bias, -40.0, 40.0)
        probabilities = 1.0 / (1.0 + np.exp(-logits))
        errors = probabilities - labels
        gradient = (features.T @ errors) / example_count + regularization * weights
        bias_gradient = float(np.mean(errors))
        weights -= learning_rate * gradient
        bias -= learning_rate * bias_gradient

    return weights, bias


def train_model(data_dir: Path, model_path: Path, epochs: int = 1200) -> dict:
    reviews, labels, class_counts = load_training_data(data_dir)
    features = np.stack([text_features(review) for review in reviews])
    weights, bias = fit_logistic_regression(features, labels, epochs=epochs)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(model_path, "w") as model_file:
        model_file.attrs["format_version"] = MODEL_FORMAT_VERSION
        model_file.attrs["model_type"] = "hashed_word_character_logistic_regression"
        model_file.attrs["positive_label"] = "POSITIVE"
        model_file.attrs["negative_label"] = "NEGATIVE"
        model_file.attrs["training_examples"] = len(reviews)
        model_file.attrs["positive_examples"] = class_counts["positive"]
        model_file.attrs["negative_examples"] = class_counts["negative"]
        model_file.attrs["epochs"] = epochs
        model_file.attrs["bias"] = bias
        model_file.create_dataset("weights", data=weights, compression="gzip")

    model = H5SentimentModel(str(model_path))
    predictions = model.predict(reviews)
    accuracy = sum(
        (prediction["label"] == "POSITIVE") == bool(label)
        for prediction, label in zip(predictions, labels)
    ) / len(reviews)

    return {
        "path": model_path,
        "examples": len(reviews),
        "positive": class_counts["positive"],
        "negative": class_counts["negative"],
        "accuracy": accuracy,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=1200)
    args = parser.parse_args()

    result = train_model(args.data_dir, args.output, epochs=args.epochs)
    print(f"Saved HDF5 sentiment model: {result['path']}")
    print(
        f"Training examples: {result['examples']} "
        f"({result['positive']} positive, {result['negative']} negative; duplicates removed)"
    )
    print(f"Training-set accuracy: {result['accuracy']:.1%}")
    print("Note: the small review collection limits how well the model generalizes.")


if __name__ == "__main__":
    main()
