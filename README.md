# Multi-Modal Sentiment-Aware Product Review Summarizer

This repository implements an advanced Python pipeline for the Amazon Fine Food Reviews dataset, including preprocessing, aspect-based sentiment analysis, fake review detection, product summarization, model evaluation, and a Flask dashboard.

## Project Structure

- `data/`
  - `reviews.csv` — place the Amazon Fine Food Reviews dataset here
  - `cleaned_reviews.csv` — generated after preprocessing
- `models/` — saved model checkpoints and serialized artifacts
- `src/`
  - `preprocessing.py` — dataset cleaning, tokenization, lemmatization, helpfulness ratio, sentiment encoding
  - `absa.py` — aspect-based sentiment analysis with keyword matching, TF-IDF, and RoBERTa fine-tuning
  - `fake_detector.py` — review-level feature engineering and XGBoost fake review detector
  - `summarizer.py` — product-level summarization using BART and aspect stats
  - `evaluate.py` — evaluation metrics for sentiment and summarization
- `app.py` — Flask dashboard with Plotly visualizations
- `requirements.txt` — Python dependencies

## Setup

1. Create and activate a virtual environment:

```bash
python -m venv .venv_project
.venv_project\Scripts\activate
```

2. Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

3. Download the dataset and place `reviews.csv` into `data/`.

The `en_core_web_sm` spaCy model is included in `requirements.txt` and will be installed automatically.

## Usage

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Download dataset (optional)

```bash
python download_dataset.py --output-dir data
```

If `kagglehub` is not configured, place `reviews.csv` into `data/` manually.

### Preprocess data

```bash
python src/preprocessing.py --input data/reviews.csv --output data/cleaned_reviews.csv
```

### Train aspect sentiment model

```bash
python src/absa.py --input data/cleaned_reviews.csv --output-dir models/absa_roberta --epochs 2 --batch-size 8
```

### Train fake review detector

```bash
python src/fake_detector.py --input data/cleaned_reviews.csv --model-path models/fake_detector.json
```

### Generate product summaries

Summarize a single product:

```bash
python src/summarizer.py --input data/cleaned_reviews.csv --product-id <PRODUCT_ID>
```

Generate summaries for the top products:

```bash
python src/summarizer.py --input data/cleaned_reviews.csv --output-dir models/summaries
```

### Run the full pipeline

```bash
python run_pipeline.py --raw-data data/reviews.csv --cleaned-data data/cleaned_reviews.csv
```

For a faster development run on a dataset sample:

```bash
python run_pipeline.py --raw-data data/reviews.csv --cleaned-data data/cleaned_reviews.csv --sample-size 10000
```

To skip steps if they have already finished, use `--no-preprocess`, `--no-absa`, `--no-fake`, `--no-summarize`, or `--no-evaluate`.

### Evaluate models and summaries

```bash
python src/evaluate.py
```

### Launch dashboard

```bash
python app.py
```

### Run tests

```bash
python -m unittest discover tests
```

## Dataset

Place `reviews.csv` into the `data/` folder. If you use `download_dataset.py`, the dataset will be downloaded into `data/` automatically.

Then open `http://127.0.0.1:5000` in your browser.

## Notes

- The current modules include a complete preprocessing pipeline.
- The ABSA and summarization modules rely on Hugging Face models and may require GPU or sufficient CPU resources.
- The fake review detector uses XGBoost and a weak label heuristic for training.

## Product Intelligence Features

The dashboard is designed as an e-commerce review intelligence product, not only a model demo.

- Multi-aspect sentiment analysis across quality, price, packaging, taste/usability, and delivery.
- Ranked-review summarization with FLAN-T5/BART support.
- Explainable fake review detection with suspicious phrase highlighting.
- Sentiment, aspect, fake-vs-genuine, and trend visualizations.
- Product A vs Product B comparison.
- Positive and negative keyword extraction using TF-IDF.
- Review question answering over product review evidence.
- Downloadable PDF, CSV, and text summary reports.

## Architecture

```text
Dataset
   |
Preprocessing
   |
Aspect Sentiment + Fake Review Detection + Keyword Extraction
   |
Ranked Review Summarization
   |
Interactive Flask Dashboard
   |
Reports and Product Comparison
```
