import json
import logging
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src import preprocessing
from src.absa import ID_TO_SENTIMENT, SENTIMENT_TO_ID, assign_aspect, load_absa_model
from src.fake_detector import FEATURE_COLUMNS, load_fake_detector, prepare_fake_detector_dataset
from src.summarizer import build_product_aspect_distribution, load_summarizer, summarize_reviews_for_product

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def evaluate_sentiment_classifier(
    y_true: List[int],
    y_pred: List[int],
) -> Dict[str, object]:
    """Compute accuracy, F1, and confusion matrix metrics."""
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted")
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {"accuracy": accuracy, "f1_weighted": f1, "confusion_matrix": cm}


def evaluate_summarizer(
    references: List[str],
    hypotheses: List[str],
) -> Dict[str, float]:
    """Compute ROUGE scores for generated summaries."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []

    for reference, hypothesis in zip(references, hypotheses):
        scores = scorer.score(reference, hypothesis)
        rouge1_scores.append(scores["rouge1"].fmeasure)
        rouge2_scores.append(scores["rouge2"].fmeasure)
        rougeL_scores.append(scores["rougeL"].fmeasure)

    return {
        "rouge1": float(np.mean(rouge1_scores)) if rouge1_scores else 0.0,
        "rouge2": float(np.mean(rouge2_scores)) if rouge2_scores else 0.0,
        "rougeL": float(np.mean(rougeL_scores)) if rougeL_scores else 0.0,
    }


def save_results(metrics: Dict, output_path: str = os.path.join("results.json")) -> None:
    """Persist evaluation metrics to a JSON file."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=4)
    logger.info("Saved evaluation metrics to %s", output_path)


def prepare_absa_evaluation_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare data for ABSA model evaluation."""
    df = df.copy()
    df = df.dropna(subset=["LemmaText", "Sentiment"])
    df["Aspect"] = df["LemmaText"].apply(assign_aspect)
    df["ModelText"] = df["Aspect"] + ": " + df["LemmaText"]
    df["LabelId"] = df["Sentiment"].map(SENTIMENT_TO_ID)
    return df[["ModelText", "LabelId"]]


def predict_absa_labels(
    texts: List[str],
    tokenizer,
    model,
    batch_size: int = 16,
) -> List[int]:
    """Predict ABSA sentiment labels for a list of prepared texts."""
    model.eval()
    predictions: List[int] = []

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        inputs = tokenizer(
            batch_texts,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt",
        )
        with torch.no_grad():
            outputs = model(**inputs)
        batch_preds = outputs.logits.argmax(dim=-1).cpu().tolist()
        predictions.extend(batch_preds)

    return predictions


def evaluate_absa_model(
    df: pd.DataFrame,
    model_dir: str = os.path.join("models", "absa_roberta"),
    max_samples: int = 3000,
) -> Optional[Dict[str, object]]:
    """Evaluate the fine-tuned ABSA sentiment classifier."""
    if not os.path.isdir(model_dir):
        logger.warning("ABSA model directory does not exist: %s", model_dir)
        return None

    data = prepare_absa_evaluation_data(df)
    if data.empty:
        return None

    sample_df = data.sample(n=min(max_samples, len(data)), random_state=42)
    texts = sample_df["ModelText"].tolist()
    labels = sample_df["LabelId"].tolist()

    tokenizer, model = load_absa_model(model_dir)
    predictions = predict_absa_labels(texts, tokenizer, model)
    return evaluate_sentiment_classifier(labels, predictions)


def evaluate_fake_detector_model(
    df: pd.DataFrame,
    model_path: str = os.path.join("models", "fake_detector.json"),
) -> Optional[Dict[str, object]]:
    """Evaluate the fake review detector using engineered labels."""
    if not os.path.exists(model_path):
        logger.warning("Fake detector model does not exist: %s", model_path)
        return None

    model = load_fake_detector(model_path)
    data = prepare_fake_detector_dataset(df)
    X = data[FEATURE_COLUMNS]
    y_true = data["IsGenuine"].tolist()
    y_pred = model.predict(X).tolist()
    return evaluate_sentiment_classifier(y_true, y_pred)


def evaluate_summary_model(
    df: pd.DataFrame,
    max_products: int = 20,
    summarizer_pipeline=None,
) -> Dict[str, float]:
    """Evaluate the summarizer using ROUGE against the provided review summaries."""
    if summarizer_pipeline is None:
        summarizer_pipeline = load_summarizer()

    product_counts = df["ProductId"].value_counts().head(max_products)
    references = []
    hypotheses = []

    for product_id in product_counts.index.tolist():
        product_group = df[df["ProductId"] == product_id]
        reference = " ".join(product_group["Summary"].astype(str).tolist()).strip()
        if not reference:
            continue

        aspect_distribution = build_product_aspect_distribution(product_group)
        hypothesis = summarize_reviews_for_product(df, product_id, aspect_distribution, summarizer_pipeline)
        references.append(reference[:512])
        hypotheses.append(hypothesis)

    return evaluate_summarizer(references, hypotheses)


def run_evaluation(
    cleaned_path: str = os.path.join("data", "cleaned_reviews.csv"),
    absa_dir: str = os.path.join("models", "absa_roberta"),
    fake_model_path: str = os.path.join("models", "fake_detector.json"),
    output_path: str = os.path.join("results.json"),
) -> None:
    """Run the full evaluation pipeline and write results to disk."""
    if not os.path.exists(cleaned_path):
        raw_path = os.path.join("data", "reviews.csv")
        raw_df = preprocessing.load_dataset(raw_path)
        nlp = preprocessing.spacy.load("en_core_web_sm", disable=["parser", "ner"])
        raw_df = preprocessing.preprocess_reviews(raw_df, nlp)
        raw_df.to_csv(cleaned_path, index=False)

    df = pd.read_csv(cleaned_path)
    metrics: Dict[str, object] = {"dataset_size": len(df)}

    absa_metrics = evaluate_absa_model(df, model_dir=absa_dir)
    if absa_metrics is not None:
        metrics["absa"] = absa_metrics

    fake_metrics = evaluate_fake_detector_model(df, model_path=fake_model_path)
    if fake_metrics is not None:
        metrics["fake_review_detector"] = fake_metrics

    try:
        summarizer_pipeline = load_summarizer()
        summary_metrics = evaluate_summary_model(df, summarizer_pipeline=summarizer_pipeline)
        metrics["summarization"] = summary_metrics
    except Exception as exc:
        logger.warning("Summarizer evaluation skipped: %s", exc)

    save_results(metrics, output_path=output_path)


def main() -> None:
    run_evaluation()


if __name__ == "__main__":
    main()
