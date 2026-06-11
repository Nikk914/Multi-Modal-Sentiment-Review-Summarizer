import argparse
import logging
import os
import subprocess
import sys
from typing import Dict

from src.absa import train_aspect_sentiment_model
from src.fake_detector import train_fake_review_detector
from src.preprocessing import load_dataset, preprocess_reviews, save_cleaned_data
from src.summarizer import build_product_aspect_distribution, load_summarizer, summarize_all_products
from src.evaluate import run_evaluation

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def compute_aspect_stats_map(df, product_ids):
    return {
        product_id: build_product_aspect_distribution(df[df["ProductId"] == product_id])
        for product_id in product_ids
    }


def ensure_spacy_model(model_name: str = "en_core_web_sm"):
    try:
        import spacy
        return spacy.load(model_name, disable=["parser", "ner"])
    except Exception:
        subprocess.check_call([sys.executable, "-m", "spacy", "download", model_name])
        import spacy
        return spacy.load(model_name, disable=["parser", "ner"])


def run_pipeline(
    raw_data_path: str = "data/reviews.csv",
    cleaned_data_path: str = "data/cleaned_reviews.csv",
    absa_output_dir: str = "models/absa_roberta",
    fake_model_path: str = "models/fake_detector.json",
    summaries_output_dir: str = "models/summaries",
    results_path: str = "results.json",
    max_products: int = 20,
    sample_size: int = 0,
    run_preprocess: bool = True,
    run_absa: bool = True,
    run_fake: bool = True,
    run_summarize: bool = True,
    run_evaluate: bool = True,
) -> None:
    if run_preprocess:
        df = load_dataset(raw_data_path)
        if sample_size > 0 and len(df) > sample_size:
            logger.info("Sampling %d rows from the raw dataset", sample_size)
            df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        nlp = ensure_spacy_model()
        cleaned_df = preprocess_reviews(df, nlp)
        save_cleaned_data(cleaned_df, cleaned_data_path)
    else:
        cleaned_df = load_dataset(cleaned_data_path)
        if sample_size > 0 and len(cleaned_df) > sample_size:
            logger.info("Sampling %d rows from the cleaned dataset", sample_size)
            cleaned_df = cleaned_df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    if run_absa:
        train_aspect_sentiment_model(cleaned_df, output_dir=absa_output_dir)

    if run_fake:
        train_fake_review_detector(cleaned_df, model_path=fake_model_path)

    if run_summarize:
        summarizer = load_summarizer()
        if max_products <= 0:
            product_ids = cleaned_df["ProductId"].value_counts().index.tolist()
        else:
            product_ids = cleaned_df["ProductId"].value_counts().head(max_products).index.tolist()
        aspect_stats_map: Dict[str, Dict[str, Dict[str, int]]] = compute_aspect_stats_map(cleaned_df, product_ids)
        summarize_all_products(cleaned_df, aspect_stats_map, output_dir=summaries_output_dir)

    if run_evaluate:
        run_evaluation(
            cleaned_path=cleaned_data_path,
            absa_dir=absa_output_dir,
            fake_model_path=fake_model_path,
            output_path=results_path,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the end-to-end Amazon review summarization pipeline")
    parser.add_argument("--raw-data", default="data/reviews.csv", help="Path to raw reviews CSV")
    parser.add_argument("--cleaned-data", default="data/cleaned_reviews.csv", help="Path to save cleaned reviews CSV")
    parser.add_argument("--absa-dir", default="models/absa_roberta", help="Directory for the trained ABSA model")
    parser.add_argument("--fake-model", default="models/fake_detector.json", help="Path for the fake review detector model")
    parser.add_argument("--summaries-dir", default="models/summaries", help="Directory to save generated product summaries")
    parser.add_argument("--results-path", default="results.json", help="Path to save evaluation results")
    parser.add_argument("--max-products", type=int, default=20, help="Number of top products to summarize")
    parser.add_argument("--sample-size", type=int, default=0, help="Sample size for preprocessing and training to reduce runtime")
    parser.add_argument("--no-preprocess", action="store_true", help="Skip preprocessing if cleaned data already exists")
    parser.add_argument("--no-absa", action="store_true", help="Skip ABSA training")
    parser.add_argument("--no-fake", action="store_true", help="Skip fake review detector training")
    parser.add_argument("--no-summarize", action="store_true", help="Skip product summarization")
    parser.add_argument("--no-evaluate", action="store_true", help="Skip evaluation")
    args = parser.parse_args()

    run_pipeline(
        raw_data_path=args.raw_data,
        cleaned_data_path=args.cleaned_data,
        absa_output_dir=args.absa_dir,
        fake_model_path=args.fake_model,
        summaries_output_dir=args.summaries_dir,
        results_path=args.results_path,
        max_products=args.max_products,
        sample_size=args.sample_size,
        run_preprocess=not args.no_preprocess,
        run_absa=not args.no_absa,
        run_fake=not args.no_fake,
        run_summarize=not args.no_summarize,
        run_evaluate=not args.no_evaluate,
    )


if __name__ == "__main__":
    main()
