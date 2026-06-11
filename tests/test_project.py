import unittest
import pandas as pd
import spacy

from src import preprocessing
from src import absa
from src import fake_detector
from src import summarizer
from src import evaluate


class TestProjectCore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

    def test_clean_text_removes_html_and_special_chars(self):
        raw = "<div>Hello!!!  This is <b>great</b> &amp; amazing...</div>"
        cleaned = preprocessing.clean_text(raw)
        self.assertIn("Hello", cleaned)
        self.assertNotIn("<div>", cleaned)
        self.assertNotIn("&amp;", cleaned)

    def test_tokenize_and_lemmatize_produces_lowercase_lemmas(self):
        raw = "The dogs were running faster than the cars."
        lemmas = preprocessing.tokenize_and_lemmatize(raw, self.nlp)
        self.assertIn("dog", lemmas)
        self.assertIn("run", lemmas)
        self.assertNotIn("were", lemmas)

    def test_assign_aspect_returns_expected_aspect(self):
        self.assertEqual(absa.assign_aspect("The packaging was terrible and box ripped."), "packaging")
        self.assertEqual(absa.assign_aspect("Excellent value for the price and quality."), "price")
        self.assertEqual(absa.assign_aspect("Fast delivery, shipped quickly."), "delivery")

    def test_extract_review_features_computes_non_negative_values(self):
        text = "THIS is a sample REVIEW! Good quality." 
        features = fake_detector.extract_review_features(text, helpfulness_ratio=0.5)
        self.assertGreaterEqual(features["ReviewLength"], 0)
        self.assertGreaterEqual(features["HelpfulnessRatio"], 0.0)
        self.assertGreaterEqual(features["UniqueWordRatio"], 0.0)

    def test_build_aspect_stats_string_formats_counts(self):
        distribution = {
            "quality": {"positive": 5, "neutral": 1, "negative": 0},
            "price": {"positive": 2, "neutral": 0, "negative": 1},
        }
        text = summarizer.build_aspect_stats_string(distribution)
        self.assertIn("Quality:", text)
        self.assertIn("5/6 positive", text)
        self.assertIn("Price:", text)

    def test_evaluate_sentiment_classifier_returns_metrics(self):
        y_true = [0, 1, 2, 2, 1]
        y_pred = [0, 2, 2, 2, 1]
        metrics = evaluate.evaluate_sentiment_classifier(y_true, y_pred)
        self.assertIn("accuracy", metrics)
        self.assertIn("f1_weighted", metrics)
        self.assertEqual(len(metrics["confusion_matrix"]), 3)

    def test_build_product_aspect_distribution_counts_labels(self):
        df = pd.DataFrame(
            {
                "ProductId": ["A", "A", "B"],
                "LemmaText": ["quality good", "price cheap", "delivery fast"],
                "Sentiment": ["positive", "negative", "neutral"],
            }
        )
        distribution = summarizer.build_product_aspect_distribution(df[df["ProductId"] == "A"])
        self.assertEqual(distribution["quality"]["positive"], 1)
        self.assertEqual(distribution["price"]["negative"], 1)


if __name__ == "__main__":
    unittest.main()
