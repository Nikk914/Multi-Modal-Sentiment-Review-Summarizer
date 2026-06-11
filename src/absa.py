import argparse
import os
import logging
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

ASPECT_KEYWORDS = {
    "quality": ["quality", "durable", "material", "build", "design", "performance"],
    "price": ["price", "expensive", "cheap", "value", "cost", "affordable"],
    "packaging": ["packaging", "package", "box", "wrap", "sealed", "presentation"],
    "taste/usability": ["taste", "flavor", "usability", "user", "texture", "experience"],
    "delivery": ["delivery", "shipping", "arrival", "delay", "fast", "late"],
}

POSITIVE_CUES = {
    "amazing", "awesome", "best", "delicious", "excellent", "fresh", "good", "great",
    "healthy", "love", "nice", "perfect", "recommend", "satisfied", "tasty", "wonderful",
}

NEGATIVE_CUES = {
    "awful", "bad", "bitter", "broken", "damaged", "disappointed", "expensive", "hate",
    "late", "leak", "poor", "stale", "terrible", "waste", "watery", "worst",
}

MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment"

SENTIMENT_TO_ID = {"negative": 0, "neutral": 1, "positive": 2}
ID_TO_SENTIMENT = {value: key for key, value in SENTIMENT_TO_ID.items()}


def assign_aspect(review_text: str) -> str:
    """Assign an aspect to a review using keyword matching and TF-IDF similarity."""
    review_text = review_text.lower() if isinstance(review_text, str) else ""
    keyword_counts = {aspect: sum(review_text.count(word) for word in keywords)
                      for aspect, keywords in ASPECT_KEYWORDS.items()}

    if max(keyword_counts.values(), default=0) > 0:
        return max(keyword_counts, key=keyword_counts.get)

    # Fall back to TF-IDF similarity when keyword signals are weak
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    corpus = [review_text] + [" ".join(keywords) for keywords in ASPECT_KEYWORDS.values()]
    tfidf_matrix = vectorizer.fit_transform(corpus)
    review_vector = tfidf_matrix[0]
    aspect_vectors = tfidf_matrix[1:]
    scores = review_vector.dot(aspect_vectors.T).toarray().flatten()
    best_idx = int(np.argmax(scores)) if len(scores) else 0
    return list(ASPECT_KEYWORDS.keys())[best_idx]


def split_review_sentences(review_text: str) -> List[str]:
    """Split a review into sentence-like clauses for multi-aspect analysis."""
    if not isinstance(review_text, str):
        return []
    parts = re.split(r"(?<=[.!?])\s+|\s+(?:but|however|although|though|while)\s+", review_text, flags=re.I)
    return [part.strip() for part in parts if part and part.strip()]


def infer_rule_based_sentiment(text: str) -> str:
    """Lightweight fallback sentiment for aspect snippets when a model is unavailable."""
    lowered = text.lower()
    positive_hits = sum(1 for cue in POSITIVE_CUES if cue in lowered)
    negative_hits = sum(1 for cue in NEGATIVE_CUES if cue in lowered)
    if positive_hits > negative_hits:
        return "positive"
    if negative_hits > positive_hits:
        return "negative"
    return "neutral"


def detect_aspects_in_text(text: str) -> List[str]:
    """Return all aspects mentioned in a sentence or clause."""
    lowered = text.lower() if isinstance(text, str) else ""
    aspects = [
        aspect
        for aspect, keywords in ASPECT_KEYWORDS.items()
        if any(keyword in lowered for keyword in keywords)
    ]
    return aspects or [assign_aspect(lowered)]


def analyze_multi_aspect_sentiment(
    review_text: str,
    tokenizer=None,
    model=None,
) -> Dict[str, Dict[str, int]]:
    """Analyze every mentioned aspect instead of forcing a review into one aspect."""
    distribution: Dict[str, Dict[str, int]] = {
        aspect: {"negative": 0, "neutral": 0, "positive": 0}
        for aspect in ASPECT_KEYWORDS
    }

    sentences = split_review_sentences(review_text) or [review_text]
    for sentence in sentences:
        for aspect in detect_aspects_in_text(sentence):
            if tokenizer is not None and model is not None:
                sentiment = predict_sentiment(sentence, aspect, tokenizer, model)
            else:
                sentiment = infer_rule_based_sentiment(sentence)
            distribution[aspect][sentiment] += 1

    return distribution


def prepare_aspect_dataset(df: pd.DataFrame) -> Dataset:
    """Construct a Hugging Face dataset with aspect labels for training."""
    df = df.copy()
    df = df.dropna(subset=["LemmaText", "Sentiment"])
    df["Aspect"] = df["LemmaText"].apply(assign_aspect)
    df["TextForModel"] = df["Aspect"] + ": " + df["LemmaText"]
    sentiment_to_id = {"negative": 0, "neutral": 1, "positive": 2}
    df["SentimentEncoded"] = df["Sentiment"].map(sentiment_to_id)

    dataset = Dataset.from_pandas(df[["TextForModel", "SentimentEncoded"]].rename(columns={
        "TextForModel": "text",
        "SentimentEncoded": "label",
    }))
    return dataset


def tokenize_function(examples, tokenizer):
    return tokenizer(examples["text"], truncation=True, padding="longest", max_length=128)


def train_aspect_sentiment_model(
    df: pd.DataFrame,
    output_dir: str = os.path.join("models", "absa_roberta"),
    num_train_epochs: int = 2,
    batch_size: int = 8,
) -> None:
    """Fine-tune a RoBERTa model for aspect-level sentiment classification."""
    os.makedirs(output_dir, exist_ok=True)
    dataset = prepare_aspect_dataset(df)

    train_df, eval_df = train_test_split(dataset.to_pandas(), test_size=0.2, random_state=42, stratify=dataset.to_pandas()["label"])
    train_dataset = Dataset.from_pandas(train_df)
    eval_dataset = Dataset.from_pandas(eval_df)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3)

    train_dataset = train_dataset.map(lambda x: tokenize_function(x, tokenizer), batched=True)
    eval_dataset = eval_dataset.map(lambda x: tokenize_function(x, tokenizer), batched=True)
    train_dataset = train_dataset.remove_columns([c for c in train_dataset.column_names if c not in ["input_ids", "attention_mask", "label"]])
    eval_dataset = eval_dataset.remove_columns([c for c in eval_dataset.column_names if c not in ["input_ids", "attention_mask", "label"]])

    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_train_epochs,
        weight_decay=0.01,
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        accuracy = (predictions == labels).astype(float).mean()
        return {"accuracy": accuracy}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Saved aspect sentiment model to %s", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an ABSA aspect-level sentiment model")
    parser.add_argument("--input", default=os.path.join("data", "cleaned_reviews.csv"), help="Path to the cleaned reviews CSV")
    parser.add_argument("--output-dir", default=os.path.join("models", "absa_roberta"), help="Directory to save the fine-tuned ABSA model")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Training batch size")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    train_aspect_sentiment_model(df, output_dir=args.output_dir, num_train_epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()


def load_absa_model(model_dir: str = os.path.join("models", "absa_roberta")):
    """Load the fine-tuned RoBERTa aspect sentiment model."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    return tokenizer, model


def predict_sentiment(review_text: str, aspect: str, tokenizer, model) -> str:
    """Predict sentiment for a review and assigned aspect."""
    combined_text = f"{aspect}: {review_text}"
    inputs = tokenizer(combined_text, return_tensors="pt", truncation=True, max_length=128, padding=True)
    outputs = model(**inputs)
    predicted = int(outputs.logits.argmax(dim=-1).item())
    return ID_TO_SENTIMENT[predicted]


def aspect_sentiment_distribution(
    df: pd.DataFrame,
    model_dir: Optional[str] = None,
) -> Dict[str, Dict[str, int]]:
    """Return per-aspect sentiment counts for a collection of reviews."""
    if model_dir is None:
        model_dir = os.path.join("models", "absa_roberta")

    tokenizer, model = load_absa_model(model_dir)
    distribution: Dict[str, Dict[str, int]] = {
        aspect: {"negative": 0, "neutral": 0, "positive": 0}
        for aspect in ASPECT_KEYWORDS
    }

    for _, row in df.iterrows():
        aspect = assign_aspect(row["LemmaText"])
        sentiment = predict_sentiment(row["LemmaText"], aspect, tokenizer, model)
        distribution[aspect][sentiment] += 1

    logger.info("Computed aspect sentiment distribution")
    return distribution
