import argparse
import os
import re
import logging
from typing import Optional

import numpy as np
import pandas as pd
import spacy
from spacy.language import Language
from tqdm import tqdm

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load the Amazon Fine Food Reviews dataset from CSV."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    logger.info("Loaded dataset with %d rows", len(df))
    return df


def clean_text(text: str) -> str:
    """Remove HTML tags and special characters from review text."""
    if not isinstance(text, str):
        return ""

    # Strip HTML tags and collapse whitespace
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^A-Za-z0-9\s\.,!?'\"\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_and_lemmatize(text: str, nlp: Language) -> str:
    """Tokenize review text and return a cleaned lemmatized string."""
    if not isinstance(text, str) or not text:
        return ""

    doc = nlp(text)
    tokens = []
    for token in doc:
        if token.is_stop or token.is_punct or token.like_num:
            continue
        lemma = token.lemma_.lower().strip()
        if lemma:
            tokens.append(lemma)

    return " ".join(tokens)


def build_helpfulness_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Create a HelpfulnessRatio feature from numerator and denominator."""
    df = df.copy()
    df["HelpfulnessDenominator"] = df["HelpfulnessDenominator"].replace(0, np.nan)
    df["HelpfulnessRatio"] = df["HelpfulnessNumerator"] / df["HelpfulnessDenominator"]
    df["HelpfulnessRatio"] = df["HelpfulnessRatio"].fillna(0.0)
    return df


def encode_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Encode review sentiment labels based on the Score values."""
    def sentiment_label(score: float) -> str:
        if score >= 4:
            return "positive"
        if score == 3:
            return "neutral"
        return "negative"

    df = df.copy()
    df["Sentiment"] = df["Score"].apply(sentiment_label)
    df["SentimentLabel"] = df["Sentiment"].map({"negative": 0, "neutral": 1, "positive": 2})
    return df


def preprocess_reviews(df: pd.DataFrame, nlp: Optional[Language] = None) -> pd.DataFrame:
    """Clean and preprocess the reviews dataset."""
    if nlp is None:
        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

    df = df.dropna(subset=["Text", "Summary", "Score", "HelpfulnessNumerator", "HelpfulnessDenominator"])
    df = df.copy()

    logger.info("Cleaning raw text fields")
    df["CleanText"] = df["Text"].astype(str).apply(clean_text)

    logger.info("Tokenizing and lemmatizing review text using spaCy pipeline")
    texts = df["CleanText"].astype(str).tolist()
    lemmas = []
    for doc in tqdm(
        nlp.pipe(texts, batch_size=2000, n_process=2),
        total=len(texts),
        desc="lemmatizing",
    ):
        tokens = []
        for token in doc:
            if token.is_stop or token.is_punct or token.like_num:
                continue
            lemma = token.lemma_.lower().strip()
            if lemma:
                tokens.append(lemma)
        lemmas.append(" ".join(tokens))
    df["LemmaText"] = lemmas

    df = build_helpfulness_ratio(df)
    df = encode_sentiment(df)

    return df


def save_cleaned_data(df: pd.DataFrame, output_path: str) -> None:
    """Save the cleaned DataFrame to disk."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info("Saved cleaned data to %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess Amazon Fine Food Reviews dataset")
    parser.add_argument("--input", default=os.path.join("data", "reviews.csv"), help="Path to raw reviews CSV")
    parser.add_argument("--output", default=os.path.join("data", "cleaned_reviews.csv"), help="Path to save cleaned CSV")
    args = parser.parse_args()

    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    raw_df = load_dataset(args.input)
    cleaned_df = preprocess_reviews(raw_df, nlp)
    save_cleaned_data(cleaned_df, args.output)


if __name__ == "__main__":
    main()
