import argparse
import os
import logging
from typing import List

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

FEATURE_COLUMNS = [
    "ReviewLength",
    "HelpfulnessRatio",
    "PunctuationCount",
    "ExclamationCount",
    "AllCapsRatio",
    "UniqueWordRatio",
]


def extract_review_features(text: str, helpfulness_ratio: float = 0.0) -> dict:
    """Compute handcrafted features used to detect suspicious reviews."""
    if not isinstance(text, str):
        text = ""

    tokens = text.split()
    total_words = len(tokens) if len(tokens) > 0 else 1
    uppercase_words = sum(1 for token in tokens if token.isupper() and len(token) > 1)
    unique_words = len(set(token.lower().strip(".,!?;:'\"") for token in tokens))

    return {
        "ReviewLength": len(text),
        "HelpfulnessRatio": float(helpfulness_ratio),
        "PunctuationCount": sum(text.count(p) for p in ".,!?;:"),
        "ExclamationCount": text.count("!"),
        "AllCapsRatio": uppercase_words / total_words,
        "UniqueWordRatio": unique_words / total_words,
    }


def prepare_fake_detector_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Build a feature DataFrame and weak labels for fake review detection."""
    df = df.copy()
    df["ReviewLength"] = df["CleanText"].astype(str).apply(len)
    df["PunctuationCount"] = df["CleanText"].apply(lambda text: sum(text.count(p) for p in ".,!?;:"))
    df["ExclamationCount"] = df["CleanText"].str.count("!")
    df["AllCapsRatio"] = df["CleanText"].apply(lambda text: sum(1 for token in text.split() if token.isupper() and len(token) > 1) / max(len(text.split()), 1))
    df["UniqueWordRatio"] = df["CleanText"].apply(lambda text: len(set(t.lower().strip(".,!?;:'\"" ) for t in text.split())) / max(len(text.split()), 1))

    def weak_label(row):
        if row["HelpfulnessRatio"] < 0.15 or row["Score"] <= 2 or row["ReviewLength"] < 20:
            return 0
        return 1

    df["IsGenuine"] = df.apply(weak_label, axis=1)
    return df


def train_fake_review_detector(
    df: pd.DataFrame,
    model_path: str = os.path.join("models", "fake_detector.json"),
) -> XGBClassifier:
    """Train an XGBoost classifier to detect suspicious reviews."""
    df = prepare_fake_detector_dataset(df)
    X = df[FEATURE_COLUMNS]
    y = df["IsGenuine"]

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = XGBClassifier(use_label_encoder=False, eval_metric="logloss", n_estimators=100, max_depth=4, random_state=42)
    model.fit(X_train, y_train)

    score = model.score(X_val, y_val)
    logger.info("Fake detector validation accuracy: %.4f", score)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    model.save_model(model_path)
    logger.info("Saved fake review detector to %s", model_path)
    return model


def load_fake_detector(model_path: str = os.path.join("models", "fake_detector.json")) -> XGBClassifier:
    """Load a trained XGBoost fake review detector model."""
    model = XGBClassifier()
    model.load_model(model_path)
    return model


def predict_genuine_probability(text: str, helpfulness_ratio: float, model: XGBClassifier) -> float:
    """Return the probability that a review is genuine."""
    features = extract_review_features(text, helpfulness_ratio)
    values = [features[col] for col in FEATURE_COLUMNS]
    prob = model.predict_proba([values])[0][1]
    return float(prob)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the fake review detector")
    parser.add_argument("--input", default=os.path.join("data", "cleaned_reviews.csv"), help="Path to the cleaned reviews CSV")
    parser.add_argument("--model-path", default=os.path.join("models", "fake_detector.json"), help="Path to save the trained fake detector model")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    train_fake_review_detector(df, model_path=args.model_path)


if __name__ == "__main__":
    main()
