"""Small hashed-text classifier saved as an HDF5 model."""

import hashlib
import re

import h5py
import numpy as np


WORD_FEATURES = 4096
CHAR_FEATURES = 4096
FEATURE_COUNT = WORD_FEATURES + CHAR_FEATURES
MODEL_FORMAT_VERSION = 1
WORD_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)


def _feature_index(namespace: str, value: str, feature_count: int) -> int:
    digest = hashlib.blake2b(
        f"{namespace}:{value}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "little") % feature_count


def text_features(text: str) -> np.ndarray:
    """Map a review to normalized word n-gram and character n-gram features."""
    vector = np.zeros(FEATURE_COUNT, dtype=np.float32)
    normalized = " ".join((text or "").casefold().split())

    words = WORD_PATTERN.findall(normalized)
    word_counts: dict[int, float] = {}
    for word in words:
        index = _feature_index("word", word, WORD_FEATURES)
        word_counts[index] = word_counts.get(index, 0.0) + 1.0
    for left, right in zip(words, words[1:]):
        bigram = f"{left}\x1f{right}"
        index = _feature_index("bigram", bigram, WORD_FEATURES)
        word_counts[index] = word_counts.get(index, 0.0) + 1.0

    if word_counts:
        norm = sum(value * value for value in word_counts.values()) ** 0.5
        for index, value in word_counts.items():
            vector[index] = value / norm

    character_counts: dict[int, float] = {}
    padded_text = f" {normalized} "
    for ngram_size in (3, 4):
        for start in range(max(0, len(padded_text) - ngram_size + 1)):
            ngram = padded_text[start : start + ngram_size]
            index = WORD_FEATURES + _feature_index("char", ngram, CHAR_FEATURES)
            character_counts[index] = character_counts.get(index, 0.0) + 1.0

    if character_counts:
        norm = sum(value * value for value in character_counts.values()) ** 0.5
        for index, value in character_counts.items():
            vector[index] = value / norm

    return vector


class H5SentimentModel:
    """Load and run the logistic-regression classifier stored in an HDF5 file."""

    def __init__(self, model_path: str):
        with h5py.File(model_path, "r") as model_file:
            version = int(model_file.attrs["format_version"])
            if version != MODEL_FORMAT_VERSION:
                raise ValueError(f"Unsupported sentiment model format: {version}")
            self.weights = np.asarray(model_file["weights"], dtype=np.float32)
            self.bias = float(model_file.attrs["bias"])

        if self.weights.shape != (FEATURE_COUNT,):
            raise ValueError("The HDF5 sentiment model has an invalid feature shape.")

    def predict(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []

        features = np.stack([text_features(text) for text in texts])
        logits = np.clip(features @ self.weights + self.bias, -40.0, 40.0)
        positive_probabilities = 1.0 / (1.0 + np.exp(-logits))

        results = []
        for probability in positive_probabilities:
            is_positive = probability >= 0.5
            results.append({
                "label": "POSITIVE" if is_positive else "NEGATIVE",
                "score": round(float(probability if is_positive else 1.0 - probability), 4),
            })
        return results
