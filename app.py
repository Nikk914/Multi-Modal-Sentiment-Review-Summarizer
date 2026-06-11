import logging
import os
import csv
import io
import re
from typing import Dict, Optional

import pandas as pd
import plotly.graph_objs as go
import plotly.io as pio
from flask import Flask, Response, render_template_string, request
from markupsafe import escape

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.absa import analyze_multi_aspect_sentiment, assign_aspect, load_absa_model, predict_sentiment
from src.fake_detector import FEATURE_COLUMNS, extract_review_features, load_fake_detector, predict_genuine_probability
from src.summarizer import build_product_aspect_distribution, load_summarizer, summarize_reviews_for_product

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

app = Flask(__name__)
DATA_PATH = os.path.join("data", "cleaned_reviews.csv")
ABSA_MODEL_DIR = os.path.join("models", "absa_roberta")
FAKE_MODEL_PATH = os.path.join("models", "fake_detector.json")

try:
    reviews_df = pd.read_csv(DATA_PATH)
    logger.info("Loaded cleaned reviews from %s", DATA_PATH)
except FileNotFoundError:
    reviews_df = pd.DataFrame()
    logger.warning("Cleaned reviews CSV not found at %s", DATA_PATH)

try:
    absa_tokenizer, absa_model = load_absa_model(ABSA_MODEL_DIR)
except Exception:
    absa_tokenizer, absa_model = None, None
    logger.warning("ABSA model not available; please train it first.")

try:
    fake_model = load_fake_detector(FAKE_MODEL_PATH)
except Exception:
    fake_model = None
    logger.warning("Fake review detector not available; please train it first.")

summarizer_pipeline = None
summarizer_load_attempted = False


def build_dataset_stats() -> Dict[str, object]:
    """Return high-level dashboard metrics for the loaded review data."""
    if reviews_df.empty:
        return {
            "reviews": 0,
            "products": 0,
            "avg_score": "N/A",
            "positive_rate": "N/A",
        }

    positive_rate = "N/A"
    if "Sentiment" in reviews_df.columns and len(reviews_df) > 0:
        positive_rate = f"{(reviews_df['Sentiment'].eq('positive').mean() * 100):.1f}%"

    avg_score = "N/A"
    if "Score" in reviews_df.columns and not reviews_df["Score"].isna().all():
        avg_score = f"{reviews_df['Score'].mean():.2f}"

    return {
        "reviews": f"{len(reviews_df):,}",
        "products": f"{reviews_df['ProductId'].nunique():,}" if "ProductId" in reviews_df.columns else 0,
        "avg_score": avg_score,
        "positive_rate": positive_rate,
    }


def build_product_options(limit: int = 20) -> list[str]:
    """Return common product ids for quick dashboard exploration."""
    if reviews_df.empty or "ProductId" not in reviews_df.columns:
        return []
    return reviews_df["ProductId"].value_counts().head(limit).index.astype(str).tolist()


def build_review_preview(product_reviews: pd.DataFrame, limit: int = 5) -> list[Dict[str, object]]:
    """Build compact review rows for the dashboard."""
    preview_columns = ["Score", "Summary", "Sentiment", "HelpfulnessRatio", "CleanText"]
    available_columns = [column for column in preview_columns if column in product_reviews.columns]
    if not available_columns:
        return []

    rows = []
    for _, row in product_reviews.head(limit)[available_columns].iterrows():
        rows.append(
            {
                "score": row.get("Score", "N/A"),
                "summary": row.get("Summary", "No summary"),
                "sentiment": row.get("Sentiment", "unknown"),
                "helpfulness": f"{float(row.get('HelpfulnessRatio', 0.0)):.2f}",
                "text": str(row.get("CleanText", ""))[:220],
            }
        )
    return rows


def merge_aspect_distributions(
    base: Dict[str, Dict[str, int]],
    incoming: Dict[str, Dict[str, int]],
) -> Dict[str, Dict[str, int]]:
    """Add one aspect sentiment distribution into another."""
    for aspect, counts in incoming.items():
        if aspect not in base:
            base[aspect] = {"positive": 0, "neutral": 0, "negative": 0}
        for sentiment, value in counts.items():
            base[aspect][sentiment] = base[aspect].get(sentiment, 0) + int(value)
    return base


def empty_aspect_stats() -> Dict[str, Dict[str, int]]:
    return {
        aspect: {"positive": 0, "neutral": 0, "negative": 0}
        for aspect in ["quality", "price", "packaging", "taste/usability", "delivery"]
    }


SUSPICIOUS_TERMS = [
    "amazing", "best product ever", "miracle", "guaranteed", "perfect", "life changing",
    "buy now", "must buy", "awesome awesome", "five stars", "worst product ever",
]


def explain_fake_review(text: str, helpfulness_ratio: float, probability: Optional[float]) -> Dict[str, object]:
    """Return a human-readable fake/genuine explanation."""
    features = extract_review_features(text, helpfulness_ratio)
    reasons = []
    suspicious = []
    lowered = text.lower()

    if features["ReviewLength"] < 60:
        reasons.append("Very short review")
        suspicious.append("short")
    if features["ExclamationCount"] >= 3:
        reasons.append("Excessive exclamation marks")
        suspicious.append("!")
    if features["AllCapsRatio"] > 0.18:
        reasons.append("High all-caps word ratio")
    if features["UniqueWordRatio"] < 0.45:
        reasons.append("Repeated phrases or low vocabulary variety")
    for term in SUSPICIOUS_TERMS:
        if term in lowered:
            reasons.append(f"Suspicious phrase: {term}")
            suspicious.append(term)

    if not reasons:
        reasons = ["Balanced language", "Specific product details", "Natural sentence structure"]

    label = "Likely Genuine Review"
    if probability is not None and probability < 0.55:
        label = "Potentially Fake Review"
    if len(reasons) >= 2 and any(reason.startswith(("Excessive", "Suspicious", "Very short", "Repeated")) for reason in reasons):
        label = "Potentially Fake Review"

    return {"label": label, "reasons": reasons[:5], "suspicious_terms": suspicious}


def highlight_suspicious_words(text: str, suspicious_terms: list[str]) -> str:
    """Highlight suspicious phrases for display in the dashboard."""
    highlighted = str(escape(text))
    for term in sorted(set(suspicious_terms), key=len, reverse=True):
        if not term or term == "short":
            continue
        pattern = re.compile(re.escape(term), flags=re.IGNORECASE)
        highlighted = pattern.sub(lambda match: f"<mark>{match.group(0)}</mark>", highlighted)
    return highlighted


def extract_sentiment_keywords(product_reviews: pd.DataFrame, sentiment: str, limit: int = 8) -> list[str]:
    """Extract top TF-IDF keywords for a sentiment slice."""
    if product_reviews.empty or "CleanText" not in product_reviews.columns:
        return []
    subset = product_reviews
    if "Sentiment" in product_reviews.columns:
        subset = product_reviews[product_reviews["Sentiment"].eq(sentiment)]
    texts = subset["CleanText"].dropna().astype(str).head(300).tolist()
    if not texts:
        return []
    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=1200, ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(texts)
        scores = matrix.mean(axis=0).A1
        terms = vectorizer.get_feature_names_out()
        ranked = sorted(zip(terms, scores), key=lambda item: item[1], reverse=True)
        return [term for term, _ in ranked[:limit]]
    except ValueError:
        return []


def build_sentiment_pie(product_reviews: pd.DataFrame) -> Optional[str]:
    if product_reviews.empty or "Sentiment" not in product_reviews.columns:
        return None
    counts = product_reviews["Sentiment"].value_counts()
    fig = go.Figure(
        data=[
            go.Pie(
                labels=counts.index.tolist(),
                values=counts.values.tolist(),
                hole=0.45,
                marker={"colors": ["#22c55e", "#94a3b8", "#ef4444"]},
            )
        ]
    )
    fig.update_layout(title="Sentiment Split", paper_bgcolor="rgba(0,0,0,0)", font={"color": "#e5edf7"})
    return pio.to_json(fig)


def build_fake_review_chart(product_reviews: pd.DataFrame) -> Optional[str]:
    if fake_model is None or product_reviews.empty:
        return None
    genuine = 0
    suspicious = 0
    for _, row in product_reviews.head(250).iterrows():
        probability = predict_genuine_probability(
            str(row.get("CleanText", "")),
            float(row.get("HelpfulnessRatio", 0.0)),
            fake_model,
        )
        if probability >= 0.55:
            genuine += 1
        else:
            suspicious += 1
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Genuine", "Potentially fake"],
                values=[genuine, suspicious],
                hole=0.45,
                marker={"colors": ["#22c55e", "#ef4444"]},
            )
        ]
    )
    fig.update_layout(title="Fake vs Genuine", paper_bgcolor="rgba(0,0,0,0)", font={"color": "#e5edf7"})
    return pio.to_json(fig)


def build_review_trend_chart(product_reviews: pd.DataFrame) -> Optional[str]:
    if product_reviews.empty or "Time" not in product_reviews.columns or "Sentiment" not in product_reviews.columns:
        return None
    trend_df = product_reviews.copy()
    trend_df["Month"] = pd.to_datetime(trend_df["Time"], unit="s", errors="coerce").dt.to_period("M").astype(str)
    trend_df = trend_df.dropna(subset=["Month"])
    if trend_df.empty:
        return None
    grouped = trend_df.groupby(["Month", "Sentiment"]).size().unstack(fill_value=0).tail(12)
    totals = grouped.sum(axis=1).replace(0, 1)
    positive_rate = grouped.get("positive", 0) / totals * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=positive_rate.index, y=positive_rate.values, mode="lines+markers", line={"color": "#38bdf8"}))
    fig.update_layout(
        title="Positive Sentiment Trend",
        yaxis_title="Positive %",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5edf7"},
    )
    return pio.to_json(fig)


def build_product_comparison(product_a: str, product_b: str) -> Optional[Dict[str, object]]:
    """Compare two products by aspect positivity and average score."""
    if reviews_df.empty or not product_a or not product_b:
        return None
    rows = []
    for product_id in [product_a, product_b]:
        group = reviews_df[reviews_df["ProductId"] == product_id]
        if group.empty:
            rows.append({"product": product_id, "avg_score": "N/A", "aspects": {}})
            continue
        distribution = build_product_aspect_distribution(group)
        aspects = {}
        for aspect, counts in distribution.items():
            total = sum(counts.values()) or 1
            aspects[aspect] = round((counts.get("positive", 0) / total) * 100, 1)
        rows.append({"product": product_id, "avg_score": f"{group['Score'].mean():.2f}", "aspects": aspects})
    return {"products": rows, "aspects": ["quality", "price", "packaging", "taste/usability", "delivery"]}


def answer_review_question(product_id: str, question: str) -> Optional[Dict[str, object]]:
    """Answer a product question by retrieving the most relevant reviews."""
    if reviews_df.empty or not product_id or not question:
        return None
    product_reviews = reviews_df[reviews_df["ProductId"] == product_id]
    texts = product_reviews.get("CleanText", pd.Series(dtype=str)).dropna().astype(str).head(800).tolist()
    if not texts:
        return None
    try:
        vectorizer = TfidfVectorizer(stop_words="english", max_features=3000, ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(texts + [question])
        scores = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    except Exception:
        return None
    top_indices = scores.argsort()[-3:][::-1]
    evidence = [texts[index][:240] for index in top_indices if scores[index] > 0]
    if not evidence:
        evidence = texts[:2]
    answer = " ".join(evidence)
    return {
        "question": question,
        "answer": f"Based on the most relevant reviews: {answer}",
        "evidence": evidence,
    }


def get_summarizer_pipeline():
    global summarizer_pipeline, summarizer_load_attempted
    if summarizer_pipeline is None and not summarizer_load_attempted:
        summarizer_load_attempted = True
        try:
            summarizer_pipeline = load_summarizer()
            logger.info("Loaded summarizer pipeline")
        except Exception as exc:
            summarizer_pipeline = None
            logger.warning("Summarization pipeline could not be loaded: %s", exc)
    return summarizer_pipeline


def build_aspect_sentiment_bar(aspect_stats: Dict[str, Dict[str, int]]) -> str:
    categories = []
    positives = []
    neutrals = []
    negatives = []

    for aspect, counts in aspect_stats.items():
        categories.append(aspect)
        positives.append(counts.get("positive", 0))
        neutrals.append(counts.get("neutral", 0))
        negatives.append(counts.get("negative", 0))

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Positive", x=categories, y=positives, marker_color="#22c55e"))
    fig.add_trace(go.Bar(name="Neutral", x=categories, y=neutrals, marker_color="#94a3b8"))
    fig.add_trace(go.Bar(name="Negative", x=categories, y=negatives, marker_color="#ef4444"))
    fig.update_layout(
        barmode="group",
        title="Aspect Sentiment Distribution",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5edf7"},
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
    )
    return pio.to_json(fig)


def build_rating_distribution(product_reviews: pd.DataFrame) -> str:
    fig = go.Figure()
    counts = product_reviews["Score"].value_counts().sort_index()
    fig.add_trace(go.Bar(x=counts.index.astype(str), y=counts.values, marker_color="#38bdf8"))
    fig.update_layout(
        title="Star Rating Distribution",
        xaxis_title="Score",
        yaxis_title="Count",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e5edf7"},
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
    )
    return pio.to_json(fig)


def analyze_product(product_id: str) -> Dict[str, object]:
    data: Dict[str, object] = {
        "aspect_chart": None,
        "summary": None,
        "fake_probability": None,
        "ratings_chart": None,
        "sentiment_chart": None,
        "fake_chart": None,
        "trend_chart": None,
        "fake_explanation": None,
        "highlighted_review": None,
        "positive_keywords": [],
        "negative_keywords": [],
        "overview": None,
        "reviews_preview": [],
    }
    if reviews_df.empty or "ProductId" not in reviews_df.columns:
        return data

    product_reviews = reviews_df[reviews_df["ProductId"] == product_id]
    if product_reviews.empty:
        return data

    avg_score = product_reviews["Score"].mean() if "Score" in product_reviews.columns else 0.0
    helpfulness = (
        product_reviews["HelpfulnessRatio"].mean()
        if "HelpfulnessRatio" in product_reviews.columns and not product_reviews["HelpfulnessRatio"].isna().all()
        else 0.0
    )
    data["overview"] = {
        "reviews": f"{len(product_reviews):,}",
        "avg_score": f"{avg_score:.2f}",
        "helpfulness": f"{helpfulness:.2f}",
        "dominant_sentiment": product_reviews["Sentiment"].mode().iloc[0]
        if "Sentiment" in product_reviews.columns and not product_reviews["Sentiment"].mode().empty
        else "unknown",
    }
    data["reviews_preview"] = build_review_preview(product_reviews)

    if "Score" in product_reviews.columns and not product_reviews["Score"].isna().all():
        data["ratings_chart"] = build_rating_distribution(product_reviews)
    data["summary"] = "Live neural summarization is unavailable. The dashboard is still showing review statistics and model signals."

    data["sentiment_chart"] = build_sentiment_pie(product_reviews)
    data["fake_chart"] = build_fake_review_chart(product_reviews)
    data["trend_chart"] = build_review_trend_chart(product_reviews)
    data["positive_keywords"] = extract_sentiment_keywords(product_reviews, "positive")
    data["negative_keywords"] = extract_sentiment_keywords(product_reviews, "negative")

    aspect_stats = empty_aspect_stats()

    if absa_tokenizer is not None and absa_model is not None:
        for _, row in product_reviews.head(250).iterrows():
            row_stats = analyze_multi_aspect_sentiment(
                str(row.get("LemmaText", row.get("CleanText", ""))),
                absa_tokenizer,
                absa_model,
            )
            merge_aspect_distributions(aspect_stats, row_stats)
    elif {"LemmaText", "Sentiment"}.issubset(product_reviews.columns):
        aspect_stats = build_product_aspect_distribution(product_reviews)

    data["aspect_chart"] = build_aspect_sentiment_bar(aspect_stats)

    summarizer = get_summarizer_pipeline()
    if summarizer is not None:
        data["summary"] = summarize_reviews_for_product(product_reviews, product_id, aspect_stats, summarizer)

    if fake_model is not None:
        probabilities = []
        for _, row in product_reviews.head(25).iterrows():
            probabilities.append(
                predict_genuine_probability(
                    str(row.get("CleanText", "")),
                    float(row.get("HelpfulnessRatio", 0.0)),
                    fake_model,
                )
            )
        if probabilities:
            data["fake_probability"] = sum(probabilities) / len(probabilities)
            sample_row = product_reviews.iloc[0]
            sample_text = str(sample_row.get("CleanText", ""))
            explanation = explain_fake_review(
                sample_text,
                float(sample_row.get("HelpfulnessRatio", 0.0)),
                data["fake_probability"],
            )
            data["fake_explanation"] = explanation
            data["highlighted_review"] = highlight_suspicious_words(sample_text, explanation["suspicious_terms"])

    return data


def analyze_raw_text(raw_text: str) -> Dict[str, Optional[str]]:
    data = {
        "aspect_chart": None,
        "summary": None,
        "fake_probability": None,
        "ratings_chart": None,
        "sentiment_chart": None,
        "fake_chart": None,
        "trend_chart": None,
        "fake_explanation": None,
        "highlighted_review": None,
        "positive_keywords": [],
        "negative_keywords": [],
    }
    if not raw_text:
        return data

    aspect_stats = analyze_multi_aspect_sentiment(raw_text, absa_tokenizer, absa_model)
    data["aspect_chart"] = build_aspect_sentiment_bar(aspect_stats)

    summarizer = get_summarizer_pipeline()
    if summarizer is not None:
        summary_result = summarizer(raw_text, max_length=120, min_length=50, do_sample=False)
        data["summary"] = summary_result[0]["summary_text"].strip()

    if fake_model is not None:
        data["fake_probability"] = predict_genuine_probability(raw_text, 0.0, fake_model)
        explanation = explain_fake_review(raw_text, 0.0, data["fake_probability"])
        data["fake_explanation"] = explanation
        data["highlighted_review"] = highlight_suspicious_words(raw_text, explanation["suspicious_terms"])

    return data


@app.route("/", methods=["GET", "POST"])
def index():
    product_id = request.form.get("product_id", "").strip()
    raw_text = request.form.get("raw_text", "").strip()
    compare_a = request.form.get("compare_a", "").strip()
    compare_b = request.form.get("compare_b", "").strip()
    review_question = request.form.get("review_question", "").strip()

    data = {
        "product_id": product_id,
        "raw_text": raw_text,
        "compare_a": compare_a,
        "compare_b": compare_b,
        "comparison": None,
        "review_question": review_question,
        "review_answer": None,
        "aspect_chart": None,
        "summary": None,
        "fake_probability": None,
        "ratings_chart": None,
        "sentiment_chart": None,
        "fake_chart": None,
        "trend_chart": None,
        "fake_explanation": None,
        "highlighted_review": None,
        "positive_keywords": [],
        "negative_keywords": [],
        "overview": None,
        "reviews_preview": [],
        "dataset_stats": build_dataset_stats(),
        "product_options": build_product_options(),
        "model_status": {
            "absa": absa_tokenizer is not None and absa_model is not None,
            "fake": fake_model is not None,
            "summarizer": summarizer_pipeline is not None,
        },
        "error": None,
    }

    if request.method == "POST":
        if compare_a and compare_b:
            data["comparison"] = build_product_comparison(compare_a, compare_b)
            if data["comparison"] is None:
                data["error"] = "Comparison is unavailable because the cleaned dataset is not loaded."
        elif product_id:
            if reviews_df.empty:
                data["error"] = "The cleaned review dataset is unavailable. Run the preprocessing pipeline first."
            else:
                result = analyze_product(product_id)
                data.update(result)
                if review_question:
                    data["review_answer"] = answer_review_question(product_id, review_question)
                if data["aspect_chart"] is None and data["summary"] is None and data["ratings_chart"] is None:
                    data["error"] = f"No data found for ProductId {product_id}."
        elif raw_text:
            data.update(analyze_raw_text(raw_text))
            if data["aspect_chart"] is None and data["summary"] is None and data["fake_probability"] is None:
                data["error"] = "No analysis models are currently available. Train or load ABSA, summarization, or fake review detector first."
        else:
            data["error"] = "Please enter a ProductId or paste raw review text."

    return render_template_string(TEMPLATE, **data)


@app.route("/export/summary/<product_id>")
def export_summary(product_id: str):
    """Download a text report for one product."""
    result = analyze_product(product_id)
    report = [
        "Product Review Intelligence Report",
        f"ProductId: {product_id}",
        "",
        "Generated Summary",
        str(result.get("summary") or "Summary unavailable."),
        "",
        "Fake Review Analysis",
        str(result.get("fake_explanation", {}).get("label", "Unavailable") if result.get("fake_explanation") else "Unavailable"),
    ]
    return Response(
        "\n".join(report),
        mimetype="text/plain",
        headers={"Content-Disposition": f"attachment; filename={product_id}_summary.txt"},
    )


@app.route("/export/reviews/<product_id>")
def export_reviews_csv(product_id: str):
    """Download review rows for one product as CSV."""
    if reviews_df.empty or "ProductId" not in reviews_df.columns:
        return Response("Dataset unavailable", status=404)
    product_reviews = reviews_df[reviews_df["ProductId"] == product_id]
    output = io.StringIO()
    writer = csv.writer(output)
    columns = [column for column in ["ProductId", "Score", "Sentiment", "Summary", "CleanText", "HelpfulnessRatio"] if column in product_reviews.columns]
    writer.writerow(columns)
    for _, row in product_reviews[columns].iterrows():
        writer.writerow([row.get(column, "") for column in columns])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={product_id}_reviews.csv"},
    )


def build_simple_pdf(title: str, lines: list[str]) -> bytes:
    """Create a minimal text PDF without external dependencies."""
    safe_lines = [line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") for line in lines]
    content_lines = ["BT", "/F1 14 Tf", "50 780 Td", f"({title}) Tj", "/F1 10 Tf"]
    for line in safe_lines[:48]:
        content_lines.append("0 -16 Td")
        content_lines.append(f"({line[:95]}) Tj")
    content_lines.append("ET")
    stream = "\n".join(content_lines).encode("latin-1", errors="replace")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj",
        b"5 0 obj << /Length " + str(len(stream)).encode() + b" >> stream\n" + stream + b"\nendstream endobj",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj + b"\n")
    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())
    pdf.extend(f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF".encode())
    return bytes(pdf)


@app.route("/export/pdf/<product_id>")
def export_pdf_report(product_id: str):
    """Download a compact PDF product intelligence report."""
    result = analyze_product(product_id)
    overview = result.get("overview") or {}
    explanation = result.get("fake_explanation") or {}
    lines = [
        f"ProductId: {product_id}",
        f"Reviews: {overview.get('reviews', 'N/A')}",
        f"Average score: {overview.get('avg_score', 'N/A')}",
        f"Dominant sentiment: {overview.get('dominant_sentiment', 'N/A')}",
        f"Fake review assessment: {explanation.get('label', 'Unavailable')}",
        "",
        "Summary:",
    ]
    lines.extend(str(result.get("summary") or "Summary unavailable.").splitlines())
    pdf = build_simple_pdf("Product Review Intelligence Report", lines)
    return Response(
        pdf,
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={product_id}_report.pdf"},
    )


TEMPLATE = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Sentiment Intelligence Dashboard</title>
    <script src="https://cdn.plot.ly/plotly-2.29.1.min.js"></script>
    <style>
      :root {
        --bg: #0b1220;
        --panel: #111a2e;
        --panel-soft: #17233a;
        --line: #25344f;
        --text: #e5edf7;
        --muted: #96a5bb;
        --accent: #38bdf8;
        --good: #22c55e;
        --warn: #f59e0b;
        --bad: #ef4444;
      }

      * { box-sizing: border-box; }

      body {
        margin: 0;
        background: var(--bg);
        color: var(--text);
        font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      }

      .shell {
        max-width: 1380px;
        margin: 0 auto;
        padding: 28px;
      }

      .topbar {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 20px;
        margin-bottom: 22px;
      }

      h1 {
        margin: 0 0 8px;
        font-size: 32px;
        font-weight: 760;
      }

      .subtitle {
        margin: 0;
        color: var(--muted);
        max-width: 760px;
        line-height: 1.55;
      }

      .chips {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        justify-content: flex-end;
      }

      .chip {
        border: 1px solid var(--line);
        border-radius: 999px;
        padding: 8px 11px;
        color: var(--muted);
        background: rgba(255, 255, 255, 0.03);
        font-size: 13px;
        white-space: nowrap;
      }

      .chip.ready { color: #b7f7cb; border-color: rgba(34, 197, 94, 0.45); }
      .chip.offline { color: #fecaca; border-color: rgba(239, 68, 68, 0.45); }

      .stats {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 14px;
        margin-bottom: 18px;
      }

      .stat, .panel {
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 8px;
      }

      .stat {
        padding: 18px;
      }

      .label {
        color: var(--muted);
        font-size: 12px;
        letter-spacing: 0.08em;
        text-transform: uppercase;
      }

      .value {
        margin-top: 8px;
        font-size: 28px;
        font-weight: 760;
      }

      .layout {
        display: grid;
        grid-template-columns: 380px minmax(0, 1fr);
        gap: 18px;
      }

      .panel {
        padding: 18px;
      }

      .panel h2 {
        margin: 0 0 16px;
        font-size: 18px;
      }

      form {
        display: grid;
        gap: 14px;
      }

      .compare-fields {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
      }

      label {
        display: block;
        margin-bottom: 7px;
        color: var(--muted);
        font-size: 13px;
      }

      input, textarea, select {
        width: 100%;
        border: 1px solid var(--line);
        border-radius: 8px;
        background: #0f172a;
        color: var(--text);
        padding: 12px;
        font: inherit;
        outline: none;
      }

      textarea { min-height: 155px; resize: vertical; }

      input:focus, textarea:focus, select:focus {
        border-color: var(--accent);
        box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.14);
      }

      button {
        border: 0;
        border-radius: 8px;
        padding: 12px 14px;
        background: var(--accent);
        color: #07111f;
        font-weight: 760;
        cursor: pointer;
      }

      .alert {
        margin-top: 14px;
        padding: 12px;
        border: 1px solid rgba(245, 158, 11, 0.45);
        border-radius: 8px;
        color: #fde68a;
        background: rgba(245, 158, 11, 0.08);
      }

      .result-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
        margin-bottom: 18px;
      }

      .mini {
        padding: 14px;
        background: var(--panel-soft);
        border: 1px solid var(--line);
        border-radius: 8px;
      }

      .summary {
        white-space: pre-line;
        color: #dbeafe;
        line-height: 1.65;
      }

      .charts {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 14px;
      }

      .analytics-charts {
        margin-top: 18px;
      }

      .chart {
        min-height: 320px;
        background: var(--panel-soft);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 8px;
      }

      .probability-track {
        height: 14px;
        border-radius: 999px;
        overflow: hidden;
        background: #26344e;
        margin-top: 10px;
      }

      .probability-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, var(--warn), var(--good));
      }

      .review-list {
        display: grid;
        gap: 10px;
      }

      .review {
        padding: 12px;
        background: var(--panel-soft);
        border: 1px solid var(--line);
        border-radius: 8px;
      }

      .review-head {
        display: flex;
        justify-content: space-between;
        gap: 12px;
        color: var(--muted);
        font-size: 13px;
        margin-bottom: 7px;
      }

      .review strong { color: var(--text); }
      .review p { margin: 0; color: #cbd5e1; line-height: 1.45; }

      .keyword-row, .action-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
      }

      .keyword {
        border: 1px solid var(--line);
        border-radius: 999px;
        padding: 7px 10px;
        background: #0f172a;
        color: #dbeafe;
        font-size: 13px;
      }

      .action-link {
        display: inline-flex;
        align-items: center;
        border-radius: 8px;
        padding: 10px 12px;
        background: var(--panel-soft);
        border: 1px solid var(--line);
        color: var(--text);
        text-decoration: none;
        font-weight: 700;
      }

      mark {
        background: rgba(239, 68, 68, 0.28);
        color: #fecaca;
        border-radius: 4px;
        padding: 0 3px;
      }

      .comparison-table {
        width: 100%;
        border-collapse: collapse;
      }

      .comparison-table th, .comparison-table td {
        border-bottom: 1px solid var(--line);
        padding: 10px;
        text-align: left;
      }

      .comparison-table th { color: var(--muted); }

      @media (max-width: 980px) {
        .topbar, .layout { display: block; }
        .chips { justify-content: flex-start; margin-top: 14px; }
        .stats, .result-grid, .charts { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .panel { margin-bottom: 14px; }
      }

      @media (max-width: 640px) {
        .shell { padding: 18px; }
        .stats, .result-grid, .charts { grid-template-columns: 1fr; }
        h1 { font-size: 26px; }
      }
    </style>
  </head>
  <body>
    <main class="shell">
      <section class="topbar">
        <div>
          <h1>Sentiment Intelligence Dashboard</h1>
          <p class="subtitle">Analyze product reviews with aspect sentiment, suspicious-review scoring, rating distributions, and neural summaries from the Amazon Fine Food Reviews pipeline.</p>
        </div>
        <div class="chips">
          <span class="chip {{ 'ready' if model_status.absa else 'offline' }}">ABSA {{ 'ready' if model_status.absa else 'offline' }}</span>
          <span class="chip {{ 'ready' if model_status.fake else 'offline' }}">Fake detector {{ 'ready' if model_status.fake else 'offline' }}</span>
          <span class="chip">Summarizer lazy loaded</span>
        </div>
      </section>

      <section class="stats">
        <div class="stat"><div class="label">Reviews</div><div class="value">{{ dataset_stats.reviews }}</div></div>
        <div class="stat"><div class="label">Products</div><div class="value">{{ dataset_stats.products }}</div></div>
        <div class="stat"><div class="label">Average Score</div><div class="value">{{ dataset_stats.avg_score }}</div></div>
        <div class="stat"><div class="label">Positive Rate</div><div class="value">{{ dataset_stats.positive_rate }}</div></div>
      </section>

      <section class="layout">
        <aside class="panel">
          <h2>Analysis Input</h2>
          <form method="post">
            <div>
              <label for="quick_product">Popular products</label>
              <select id="quick_product" onchange="document.querySelector('[name=product_id]').value = this.value">
                <option value="">Select a frequent ProductId</option>
                {% for option in product_options %}
                <option value="{{ option }}" {{ 'selected' if option == product_id else '' }}>{{ option }}</option>
                {% endfor %}
              </select>
            </div>
            <div>
              <label for="product_id">ProductId</label>
              <input id="product_id" type="text" name="product_id" placeholder="B000EVG8J2" value="{{ product_id }}">
            </div>
            <div>
              <label for="review_question">Ask reviews</label>
              <input id="review_question" type="text" name="review_question" placeholder="What do customers dislike most?" value="{{ review_question }}">
            </div>
            <div>
              <label for="raw_text">Raw review text</label>
              <textarea id="raw_text" name="raw_text" placeholder="Paste a single review to classify it directly">{{ raw_text }}</textarea>
            </div>
            <div class="compare-fields">
              <div>
                <label for="compare_a">Compare Product A</label>
                <input id="compare_a" type="text" name="compare_a" placeholder="B0030VJ8YU" value="{{ compare_a }}">
              </div>
              <div>
                <label for="compare_b">Compare Product B</label>
                <input id="compare_b" type="text" name="compare_b" placeholder="B001EO5Q64" value="{{ compare_b }}">
              </div>
            </div>
            <button type="submit">Analyze</button>
          </form>
          {% if error %}
          <div class="alert">{{ error }}</div>
          {% endif %}
        </aside>

        <section>
          {% if comparison %}
          <div class="panel" style="margin-bottom: 18px;">
            <h2>Product Comparison</h2>
            <table class="comparison-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  {% for product in comparison.products %}
                  <th>{{ product.product }}</th>
                  {% endfor %}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Average rating</td>
                  {% for product in comparison.products %}
                  <td>{{ product.avg_score }}</td>
                  {% endfor %}
                </tr>
                {% for aspect in comparison.aspects %}
                <tr>
                  <td>{{ aspect.title() }}</td>
                  {% for product in comparison.products %}
                  <td>{{ product.aspects.get(aspect, 'N/A') }}%</td>
                  {% endfor %}
                </tr>
                {% endfor %}
              </tbody>
            </table>
          </div>
          {% endif %}

          {% if overview %}
          <div class="result-grid">
            <div class="mini"><div class="label">Product Reviews</div><div class="value">{{ overview.reviews }}</div></div>
            <div class="mini"><div class="label">Avg Score</div><div class="value">{{ overview.avg_score }}</div></div>
            <div class="mini"><div class="label">Helpfulness</div><div class="value">{{ overview.helpfulness }}</div></div>
            <div class="mini"><div class="label">Dominant Sentiment</div><div class="value">{{ overview.dominant_sentiment }}</div></div>
          </div>
          {% endif %}

          {% if fake_probability is not none %}
          <div class="panel" style="margin-bottom: 18px;">
            <div class="label">Genuine Review Confidence</div>
            <div class="value">{{ (fake_probability * 100) | round(1) }}%</div>
            <div class="probability-track">
              <div class="probability-fill" style="width: {{ (fake_probability * 100) | round(1) }}%;"></div>
            </div>
            {% if fake_explanation %}
            <h2 style="margin-top: 18px;">{{ fake_explanation.label }}</h2>
            <ul>
              {% for reason in fake_explanation.reasons %}
              <li>{{ reason }}</li>
              {% endfor %}
            </ul>
            {% endif %}
            {% if highlighted_review %}
            <div class="review">
              <p>{{ highlighted_review|safe }}</p>
            </div>
            {% endif %}
          </div>
          {% endif %}

          {% if review_answer %}
          <div class="panel" style="margin-bottom: 18px;">
            <h2>Review Assistant</h2>
            <div class="label">{{ review_answer.question }}</div>
            <p class="summary">{{ review_answer.answer }}</p>
          </div>
          {% endif %}

          {% if summary %}
          <div class="panel" style="margin-bottom: 18px;">
            <h2>Generated Summary</h2>
            <div class="summary">{{ summary }}</div>
            {% if product_id %}
            <div class="action-row" style="margin-top: 16px;">
              <a class="action-link" href="/export/pdf/{{ product_id }}">Download PDF</a>
              <a class="action-link" href="/export/summary/{{ product_id }}">Download Summary</a>
              <a class="action-link" href="/export/reviews/{{ product_id }}">Download CSV</a>
            </div>
            {% endif %}
          </div>
          {% endif %}

          {% if positive_keywords or negative_keywords %}
          <div class="panel" style="margin-bottom: 18px;">
            <h2>Keyword Intelligence</h2>
            {% if positive_keywords %}
            <div class="label">Top Positive Keywords</div>
            <div class="keyword-row" style="margin: 10px 0 16px;">
              {% for keyword in positive_keywords %}
              <span class="keyword">{{ keyword }}</span>
              {% endfor %}
            </div>
            {% endif %}
            {% if negative_keywords %}
            <div class="label">Top Negative Keywords</div>
            <div class="keyword-row" style="margin-top: 10px;">
              {% for keyword in negative_keywords %}
              <span class="keyword">{{ keyword }}</span>
              {% endfor %}
            </div>
            {% endif %}
          </div>
          {% endif %}

          {% if reviews_preview %}
          <div class="panel" style="margin-top: 18px;">
            <h2>Review Samples</h2>
            <div class="review-list">
              {% for review in reviews_preview %}
              <article class="review">
                <div class="review-head">
                  <span><strong>{{ review.summary }}</strong></span>
                  <span>Score {{ review.score }} | {{ review.sentiment }} | helpful {{ review.helpfulness }}</span>
                </div>
                <p>{{ review.text }}</p>
              </article>
              {% endfor %}
            </div>
          </div>
          {% endif %}

          {% if aspect_chart or ratings_chart or sentiment_chart or fake_chart or trend_chart %}
          <div class="panel analytics-charts">
            <h2>Visual Analytics</h2>
            <div class="charts">
              {% if aspect_chart %}
              <div class="chart" id="aspect-chart"></div>
              {% endif %}
              {% if ratings_chart %}
              <div class="chart" id="rating-chart"></div>
              {% endif %}
              {% if sentiment_chart %}
              <div class="chart" id="sentiment-chart"></div>
              {% endif %}
              {% if fake_chart %}
              <div class="chart" id="fake-chart"></div>
              {% endif %}
              {% if trend_chart %}
              <div class="chart" id="trend-chart"></div>
              {% endif %}
            </div>
          </div>
          {% endif %}
        </section>
      </section>
    </main>

    <script>
      const aspectData = {{ aspect_chart|safe if aspect_chart else 'null' }};
      const ratingData = {{ ratings_chart|safe if ratings_chart else 'null' }};
      const sentimentData = {{ sentiment_chart|safe if sentiment_chart else 'null' }};
      const fakeData = {{ fake_chart|safe if fake_chart else 'null' }};
      const trendData = {{ trend_chart|safe if trend_chart else 'null' }};

      function renderChart(elementId, payload) {
        if (!payload || !document.getElementById(elementId)) {
          return;
        }

        const parsed = typeof payload === 'string' ? JSON.parse(payload) : payload;
        Plotly.react(elementId, parsed.data, parsed.layout, {
          responsive: true,
          displayModeBar: false
        });
      }

      renderChart('aspect-chart', aspectData);
      renderChart('rating-chart', ratingData);
      renderChart('sentiment-chart', sentimentData);
      renderChart('fake-chart', fakeData);
      renderChart('trend-chart', trendData);
    </script>
  </body>
</html>
"""


if __name__ == "__main__":
    app.run(debug=True, port=5000)
