import argparse
import logging
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.absa import assign_aspect

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

DEFAULT_SUMMARIZER_MODEL = "google/flan-t5-large"
T5_SUMMARIZER_MODEL = "t5-base"

ASPECTS = ["quality", "price", "packaging", "taste/usability", "delivery"]
SENTIMENT_ORDER = ["positive", "neutral", "negative"]


@dataclass(frozen=True)
class RankedReview:
    """A review selected for summarization with its ranking metadata."""

    text: str
    score: float
    rating: Optional[float]
    sentiment: str
    helpfulness: float
    aspect: str


class ReviewRankingSummarizationPipeline:
    """Seq2seq summarizer wrapper that supports BART and T5 style models."""

    def __init__(self, model_name: str = DEFAULT_SUMMARIZER_MODEL):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    @property
    def is_t5(self) -> bool:
        return "t5" in self.model_name.lower()

    def __call__(
        self,
        sequences: Sequence[str] | str,
        max_length: int = 180,
        min_length: int = 50,
        **kwargs,
    ) -> List[Dict[str, str]]:
        """Generate summaries for one or more source documents."""
        if isinstance(sequences, str):
            sequences = [sequences]

        results: List[Dict[str, str]] = []
        for text in sequences:
            instruction = (
                "Summarize customer opinions about this product. Mention major strengths, "
                "major weaknesses, and overall customer satisfaction.\n\nReviews:\n"
            )
            source_text = f"{instruction}{text}" if self.is_t5 else f"{instruction}{text}"
            inputs = self.tokenizer(
                source_text,
                max_length=1024,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)

            generation_kwargs = {
                "max_length": max_length,
                "min_length": min_length,
                "num_beams": kwargs.get("num_beams", 4),
                "early_stopping": True,
                "no_repeat_ngram_size": kwargs.get("no_repeat_ngram_size", 3),
                "length_penalty": kwargs.get("length_penalty", 1.0),
                "do_sample": kwargs.get("do_sample", False),
            }

            with torch.no_grad():
                summary_ids = self.model.generate(
                    inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    **generation_kwargs,
                )

            summary_text = self.tokenizer.decode(
                summary_ids[0],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
            results.append({"summary_text": summary_text.strip()})

        return results


# Backward-compatible alias for existing imports/tests.
SimpleSummarizationPipeline = ReviewRankingSummarizationPipeline


def load_summarizer(model_name: str = DEFAULT_SUMMARIZER_MODEL) -> ReviewRankingSummarizationPipeline:
    """Create a BART/T5 summarization pipeline."""
    return ReviewRankingSummarizationPipeline(model_name)


def normalize_review_text(text: object) -> str:
    """Clean review text for ranking and summarization."""
    if not isinstance(text, str):
        return ""

    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def safe_float(value: object, default: float = 0.0) -> float:
    """Convert values from pandas rows to finite floats."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    return numeric if math.isfinite(numeric) else default


def sentiment_from_rating(rating: Optional[float]) -> str:
    """Infer sentiment when an explicit sentiment label is unavailable."""
    if rating is None:
        return "neutral"
    if rating >= 4:
        return "positive"
    if rating <= 2:
        return "negative"
    return "neutral"


def build_aspect_stats_string(aspect_distribution: Dict[str, Dict[str, int]]) -> str:
    """Return a human-readable introduction from aspect sentiment counts."""
    lines = ["Aspect sentiment summary:"]
    for aspect, sentiment_counts in aspect_distribution.items():
        total = sum(sentiment_counts.values())
        if total == 0:
            continue
        positive = sentiment_counts.get("positive", 0)
        negative = sentiment_counts.get("negative", 0)
        neutral = sentiment_counts.get("neutral", 0)
        lines.append(
            f"{aspect.title()}: {positive}/{total} positive, {neutral}/{total} neutral, {negative}/{total} negative."
        )
    return " ".join(lines)


def score_reviews_for_summary(df: pd.DataFrame) -> List[RankedReview]:
    """Rank reviews by helpfulness, informativeness, centrality, and coverage."""
    if df.empty:
        return []

    rows = []
    for _, row in df.iterrows():
        text = normalize_review_text(row.get("CleanText", row.get("Text", "")))
        if len(text.split()) < 6:
            continue

        rating_value = row.get("Score")
        rating = safe_float(rating_value, default=float("nan"))
        rating = None if math.isnan(rating) else rating
        sentiment = str(row.get("Sentiment", sentiment_from_rating(rating))).lower()
        if sentiment not in SENTIMENT_ORDER:
            sentiment = sentiment_from_rating(rating)

        lemma_or_text = row.get("LemmaText", text)
        aspect = assign_aspect(lemma_or_text)
        helpfulness = safe_float(row.get("HelpfulnessRatio", 0.0))
        rows.append(
            {
                "text": text,
                "rating": rating,
                "sentiment": sentiment,
                "aspect": aspect,
                "helpfulness": max(0.0, min(helpfulness, 1.0)),
                "word_count": len(text.split()),
            }
        )

    if not rows:
        return []

    texts = [row["text"] for row in rows]
    centrality_scores = [0.0] * len(rows)
    if len(texts) > 1:
        try:
            vectorizer = TfidfVectorizer(stop_words="english", max_features=5000, ngram_range=(1, 2))
            matrix = vectorizer.fit_transform(texts)
            similarities = cosine_similarity(matrix)
            centrality_scores = similarities.mean(axis=1).tolist()
        except ValueError:
            logger.info("TF-IDF ranking fell back to heuristic scoring because review text was too sparse.")

    ranked: List[RankedReview] = []
    for row, centrality in zip(rows, centrality_scores):
        length_score = min(row["word_count"] / 120.0, 1.0)
        sentiment_weight = 0.12 if row["sentiment"] in {"positive", "negative"} else 0.04
        rating_weight = 0.0
        if row["rating"] is not None:
            rating_weight = abs(row["rating"] - 3.0) / 2.0

        score = (
            0.36 * row["helpfulness"]
            + 0.28 * centrality
            + 0.20 * length_score
            + 0.10 * rating_weight
            + sentiment_weight
        )
        ranked.append(
            RankedReview(
                text=row["text"],
                score=float(score),
                rating=row["rating"],
                sentiment=row["sentiment"],
                helpfulness=row["helpfulness"],
                aspect=row["aspect"],
            )
        )

    return sorted(ranked, key=lambda review: review.score, reverse=True)


def select_diverse_reviews(
    ranked_reviews: Sequence[RankedReview],
    max_reviews: int = 14,
    per_sentiment: int = 5,
    per_aspect: int = 4,
) -> List[RankedReview]:
    """Select high-ranking reviews while preserving sentiment and aspect variety."""
    selected: List[RankedReview] = []
    sentiment_counts = {sentiment: 0 for sentiment in SENTIMENT_ORDER}
    aspect_counts = {aspect: 0 for aspect in ASPECTS}

    for review in ranked_reviews:
        if len(selected) >= max_reviews:
            break
        if sentiment_counts.get(review.sentiment, 0) >= per_sentiment:
            continue
        if aspect_counts.get(review.aspect, 0) >= per_aspect:
            continue
        selected.append(review)
        sentiment_counts[review.sentiment] = sentiment_counts.get(review.sentiment, 0) + 1
        aspect_counts[review.aspect] = aspect_counts.get(review.aspect, 0) + 1

    if len(selected) < min(max_reviews, len(ranked_reviews)):
        seen = {review.text for review in selected}
        for review in ranked_reviews:
            if len(selected) >= max_reviews:
                break
            if review.text not in seen:
                selected.append(review)
                seen.add(review.text)

    return selected


def build_ranked_review_document(
    product_reviews: pd.DataFrame,
    aspect_distribution: Dict[str, Dict[str, int]],
    max_reviews: int = 14,
    max_chars: int = 3500,
) -> str:
    """Build a compact evidence document from ranked, diverse reviews."""
    ranked_reviews = score_reviews_for_summary(product_reviews)
    selected_reviews = select_diverse_reviews(ranked_reviews, max_reviews=max_reviews)
    aspect_intro = build_aspect_stats_string(aspect_distribution)

    if not selected_reviews:
        fallback_text = " ".join(product_reviews.get("CleanText", pd.Series(dtype=str)).astype(str).head(8).tolist())
        return f"{aspect_intro} Review evidence: {fallback_text[:max_chars]}"

    evidence_lines = [aspect_intro, "Ranked review evidence:"]
    for index, review in enumerate(selected_reviews, start=1):
        rating = "N/A" if review.rating is None else f"{review.rating:g}"
        snippet = review.text[:420]
        evidence_lines.append(
            f"{index}. Rating {rating}, {review.sentiment}, aspect {review.aspect}, "
            f"helpfulness {review.helpfulness:.2f}: {snippet}"
        )

    return " ".join(evidence_lines)[:max_chars]


def summarize_reviews_for_product(
    df: pd.DataFrame,
    product_id: str,
    aspect_distribution: Optional[Dict[str, Dict[str, int]]] = None,
    summarizer: Optional[ReviewRankingSummarizationPipeline] = None,
    max_reviews: int = 14,
) -> str:
    """Generate a product-level summary from ranked review evidence."""
    if summarizer is None:
        summarizer = load_summarizer()

    product_reviews = df[df["ProductId"] == product_id] if "ProductId" in df.columns else df
    if product_reviews.empty:
        return "No reviews found for this product."

    if not aspect_distribution:
        aspect_distribution = build_product_aspect_distribution(product_reviews)

    source_document = build_ranked_review_document(
        product_reviews,
        aspect_distribution,
        max_reviews=max_reviews,
    )
    aspect_intro = build_aspect_stats_string(aspect_distribution)

    summary_result = summarizer(
        source_document,
        max_length=190,
        min_length=80,
        num_beams=5,
        no_repeat_ngram_size=3,
        length_penalty=1.05,
        do_sample=False,
    )
    raw_summary = summary_result[0]["summary_text"].strip()
    return f"{aspect_intro}\n\n{raw_summary}"


def summarize_all_products(
    df: pd.DataFrame,
    aspect_stats_map: Dict[str, Dict[str, Dict[str, int]]],
    output_dir: str = os.path.join("models", "summaries"),
) -> Dict[str, str]:
    """Summarize every requested product and write outputs to disk."""
    os.makedirs(output_dir, exist_ok=True)
    summarizer = load_summarizer()
    summaries: Dict[str, str] = {}

    for product_id, aspect_distribution in aspect_stats_map.items():
        summary_text = summarize_reviews_for_product(df, product_id, aspect_distribution, summarizer)
        summaries[product_id] = summary_text
        file_path = os.path.join(output_dir, f"{product_id}.txt")
        with open(file_path, "w", encoding="utf-8") as handle:
            handle.write(summary_text)

    logger.info("Saved product summaries for %d products", len(summaries))
    return summaries


def build_product_aspect_distribution(df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
    """Build aspect-level sentiment counts from the cleaned review data."""
    aspect_distribution = {
        aspect: {"negative": 0, "neutral": 0, "positive": 0}
        for aspect in ASPECTS
    }

    for _, row in df.iterrows():
        aspect = assign_aspect(row.get("LemmaText", row.get("CleanText", "")))
        if aspect not in aspect_distribution:
            aspect = "quality"

        rating = safe_float(row.get("Score"), default=float("nan"))
        sentiment = str(row.get("Sentiment", sentiment_from_rating(None if math.isnan(rating) else rating))).lower()
        if sentiment not in aspect_distribution[aspect]:
            sentiment = "neutral"
        aspect_distribution[aspect][sentiment] += 1

    return aspect_distribution


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ranked-review product summaries")
    parser.add_argument("--input", default=os.path.join("data", "cleaned_reviews.csv"), help="Path to the cleaned reviews CSV")
    parser.add_argument("--product-id", default=None, help="ProductId to summarize")
    parser.add_argument("--output-dir", default=os.path.join("models", "summaries"), help="Directory to save product summaries")
    parser.add_argument("--model-name", default=DEFAULT_SUMMARIZER_MODEL, help="BART/T5 summarization model name")
    parser.add_argument("--max-reviews", type=int, default=14, help="Ranked reviews to include in the summary prompt")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    summarizer = load_summarizer(args.model_name)

    if args.product_id:
        aspect_distribution = build_product_aspect_distribution(df[df["ProductId"] == args.product_id])
        summary = summarize_reviews_for_product(
            df,
            args.product_id,
            aspect_distribution,
            summarizer,
            max_reviews=args.max_reviews,
        )
        print(summary)
    else:
        product_ids = df["ProductId"].dropna().unique().tolist()
        summaries: Dict[str, str] = {}
        os.makedirs(args.output_dir, exist_ok=True)
        for product_id in product_ids[:50]:
            product_group = df[df["ProductId"] == product_id]
            aspect_distribution = build_product_aspect_distribution(product_group)
            summaries[product_id] = summarize_reviews_for_product(
                df,
                product_id,
                aspect_distribution,
                summarizer,
                max_reviews=args.max_reviews,
            )
            output_path = os.path.join(args.output_dir, f"{product_id}.txt")
            with open(output_path, "w", encoding="utf-8") as handle:
                handle.write(summaries[product_id])
        logger.info("Saved summaries for %d products", len(summaries))


if __name__ == "__main__":
    main()
