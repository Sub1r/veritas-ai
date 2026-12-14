"""Unit tests for preprocessing, leakage prevention, benchmarking, scraping, and prediction."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock, patch

import joblib
import pandas as pd
import pytest
import requests

from src.config import LABEL_FAKE, LABEL_REAL, SAMPLE_FAKE_NEWS, SAMPLE_REAL_NEWS
from src.predict import (
    FeatureContribution,
    PredictionResult,
    extract_linear_weights,
    load_model,
    predict_article,
)
from src.preprocessing import clean_text, preprocess_batch, strip_datelines_and_publishers
from src.scraper import ArticleScrapeError, extract_article_from_html, scrape_article
from src.train import (
    build_pipeline,
    generate_demo_dataset,
    get_candidate_models,
    load_kaggle_dataset,
    train_and_evaluate,
)


@pytest.fixture(scope="module")
def trained_demo_artifacts(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Train a temporary demo benchmark suite once for inference and schema tests."""
    tmp_dir = tmp_path_factory.mktemp("demo_artifacts")
    model_path = tmp_dir / "best_model.joblib"
    metrics_path = tmp_dir / "metrics.json"
    train_and_evaluate(demo=True, model_path=model_path, metrics_path=metrics_path)
    return model_path, metrics_path


class TestPreprocessingAndLeakagePrevention:
    """Tests for `src.preprocessing` text cleaning, dateline stripping, and edge cases."""

    def test_strips_reuters_dateline_and_publisher_tags(self) -> None:
        raw = "WASHINGTON (Reuters) - Economy grows steadily in third quarter"
        stripped = strip_datelines_and_publishers(raw)
        assert "Reuters" not in stripped
        assert "WASHINGTON" not in stripped
        assert stripped == "Economy grows steadily in third quarter"

        cleaned = clean_text(raw)
        assert "washington" not in cleaned
        assert "reuters" not in cleaned
        assert "economy" in cleaned
        assert "grow" in cleaned

    def test_strips_multiple_agency_prefixes_and_tags(self) -> None:
        raw = (
            "NEW YORK (AP) — Lawmakers met today. Meanwhile, CNN and Fox News "
            "cited an Associated Press briefing."
        )
        cleaned = clean_text(raw)
        for leaked_token in ("new", "york", "ap", "cnn", "fox", "associated", "press"):
            if leaked_token in {"new", "york"}:
                assert leaked_token not in cleaned.split()
        assert "cnn" not in cleaned.split()
        assert "reuters" not in cleaned.split()
        assert "lawmaker" in cleaned

    def test_removes_urls_html_emails_and_punctuation(self) -> None:
        raw = (
            "<p>Breaking &amp; Official Report!</p> Visit https://example.com/news "
            "or www.news-site.org and contact editor@news.org in 2026!!!"
        )
        cleaned = clean_text(raw)
        assert "http" not in cleaned
        assert "www" not in cleaned
        assert "example" not in cleaned
        assert "editor" not in cleaned
        assert "<p>" not in cleaned
        assert "&amp;" not in cleaned
        assert "2026" not in cleaned
        assert "break" in cleaned
        assert "official" in cleaned
        assert "report" in cleaned

    def test_lemmatization_normalizes_inflections(self) -> None:
        raw = "Inspectors were reporting multiple findings"
        lemmatized = clean_text(raw, lemmatize=True)
        unlemmatized = clean_text(raw, lemmatize=False)
        assert "report" in lemmatized
        assert "finding" in lemmatized
        assert "reporting" in unlemmatized

    def test_removes_stopwords_and_lowercases(self) -> None:
        raw = "The Central Bank is reviewing ALL of the quarterly reports"
        cleaned = clean_text(raw)
        tokens = cleaned.split()
        assert all(tok.islower() for tok in tokens)
        for stopword in ("the", "is", "all", "of"):
            assert stopword not in tokens
        assert "central" in tokens
        assert "bank" in tokens

    def test_empty_none_and_symbol_only_inputs(self) -> None:
        assert clean_text("") == ""
        assert clean_text("   \n\t  ") == ""
        assert clean_text(None) == ""
        assert clean_text("!!! ??? 123456 @#$%") == ""
        assert clean_text("the and or but if") == ""

    def test_preprocess_batch_preserves_length(self) -> None:
        docs = ["Federal Reserve meets today.", "", None, "https://example.com"]
        out = preprocess_batch(docs)
        assert len(out) == 4
        assert out[1] == ""
        assert out[2] == ""
        assert out[3] == ""


class TestTrainingAndBenchmarking:
    """Tests for synthetic demo generation, Kaggle loader, and 3-model benchmarking."""

    def test_generate_demo_dataset_is_balanced(self) -> None:
        df = generate_demo_dataset(n_samples=100, seed=42)
        assert len(df) == 100
        assert set(df.columns) == {"text", "label"}
        counts = df["label"].value_counts().to_dict()
        assert counts[LABEL_REAL] == 50
        assert counts[LABEL_FAKE] == 50

    def test_train_and_evaluate_benchmarks_all_three_models(
        self, trained_demo_artifacts: tuple[Path, Path]
    ) -> None:
        model_path, metrics_path = trained_demo_artifacts
        assert model_path.exists()
        assert metrics_path.exists()

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        expected_keys = {
            "dataset_source",
            "best_model_name",
            "selection_metric",
            "leakage_prevention",
            "algorithm",
            "vocabulary_size",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "cv_accuracy_mean",
            "confusion_matrix",
            "models",
        }
        assert expected_keys.issubset(metrics.keys())
        assert metrics["dataset_source"] == "synthetic_demo"
        assert metrics["leakage_prevention"] is True
        assert metrics["vocabulary_size"] > 50
        assert metrics["accuracy"] >= 0.85
        assert metrics["f1_score"] >= 0.85

        expected_models = {
            "LogisticRegression",
            "PassiveAggressiveClassifier (Calibrated)",
            "MultinomialNB",
        }
        assert expected_models == set(metrics["models"].keys())
        assert sum(1 for m in metrics["models"].values() if m["is_best"]) == 1
        assert metrics["models"][metrics["best_model_name"]]["is_best"] is True

    def test_all_three_candidate_models_support_explainability(self, tmp_path: Path) -> None:
        df = generate_demo_dataset(n_samples=80, seed=7)
        X = preprocess_batch(df["text"].tolist())
        y = df["label"].tolist()

        for idx, (name, factory) in enumerate(get_candidate_models()):
            pipe = build_pipeline(factory())
            pipe.fit(X, y)
            model_file = tmp_path / f"model_{idx}.joblib"
            joblib.dump(pipe, model_file)

            weights = extract_linear_weights(
                pipe.named_steps["clf"],
                [str(c) for c in pipe.named_steps["clf"].classes_],
            )
            assert len(weights) == len(pipe.named_steps["tfidf"].vocabulary_), name

            res = predict_article(SAMPLE_REAL_NEWS, model_path=model_file, top_k=4)
            assert res.label in {LABEL_REAL, LABEL_FAKE}
            assert len(res.top_features) > 0

    def test_kaggle_loader_missing_files_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_kaggle_dataset(tmp_path / "True.csv", tmp_path / "Fake.csv")

    def test_kaggle_loader_combines_title_and_text(self, tmp_path: Path) -> None:
        true_csv = tmp_path / "True.csv"
        fake_csv = tmp_path / "Fake.csv"
        pd.DataFrame({"title": ["Real Headline"], "text": ["Official agency report."]}).to_csv(
            true_csv, index=False
        )
        pd.DataFrame({"title": ["Fake Headline"], "text": ["Shocking secret leak!"]}).to_csv(
            fake_csv, index=False
        )
        df = load_kaggle_dataset(true_csv, fake_csv)
        assert len(df) == 2
        assert set(df["label"]) == {LABEL_REAL, LABEL_FAKE}
        assert any("Real Headline Official agency report." in t for t in df["text"])


class TestScraperMocked:
    """Mocked unit tests for `src.scraper` (no live network requests)."""

    def test_invalid_url_raises(self) -> None:
        with pytest.raises(ArticleScrapeError, match="Invalid URL"):
            scrape_article("not-a-valid-url")
        with pytest.raises(ArticleScrapeError, match="enter a news article URL"):
            scrape_article("   ")

    def test_extracts_headline_and_article_paragraphs(self) -> None:
        html_doc = """
        <html>
          <head>
            <meta property="og:title" content="Central Bank Announces Quarterly Rate Hold" />
          </head>
          <body>
            <nav><p>Home Politics World Subscribe</p></nav>
            <article>
              <h1>Central Bank Announces Quarterly Rate Hold</h1>
              <p>Policymakers voted unanimously on Wednesday to keep benchmark rates unchanged.</p>
              <p>Officials cited moderating core inflation and steady employment growth across regions.</p>
            </article>
            <footer><p>Copyright Example Media Inc.</p></footer>
          </body>
        </html>
        """
        mock_resp = Mock()
        mock_resp.status_code = 200
        mock_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
        mock_resp.text = html_doc
        mock_resp.url = "https://example.com/economy/rate-hold"

        with patch("src.scraper.requests.get", return_value=mock_resp):
            article = scrape_article("https://example.com/economy/rate-hold")

        assert article.title == "Central Bank Announces Quarterly Rate Hold"
        assert article.paragraph_count == 2
        assert "Policymakers voted unanimously" in article.body
        assert "Copyright Example Media" not in article.body

    def test_filters_short_paragraphs_and_web_boilerplate(self) -> None:
        html_doc = """
        <html>
          <body>
            <article>
              <h1>Global Grid Upgrade Moves Forward</h1>
              <p>By Staff Reporter</p>
              <p>If you buy through our affiliate links, we may earn us a commission from partners.</p>
              <p>Sign up for our daily newsletter to get more breaking alerts in your inbox.</p>
              <p>Subscribe today to learn more about our investigative reporting coverage.</p>
              <p>Energy regulators approved a multi-billion dollar transmission upgrade across three coastal states on Monday.</p>
              <p>Independent engineers confirmed the modernized substations will reduce peak summer outages by thirty percent.</p>
            </article>
          </body>
        </html>
        """
        article = extract_article_from_html(html_doc, url="https://example.com/grid-upgrade")
        assert article.paragraph_count == 2
        assert article.body.startswith("Energy regulators approved")
        assert "affiliate links" not in article.body.lower()
        assert "newsletter" not in article.body.lower()
        assert "By Staff Reporter" not in article.body

    def test_jsonld_articlebody_fallback_and_community_boilerplate_removal(self) -> None:
        jsonld_payload = {
            "@context": "https://schema.org",
            "@graph": [
                {
                    "@type": "NewsArticle",
                    "headline": "Central Railway Corridor Expands Electric Freight Fleet",
                    "articleBody": (
                        "Transport ministry officials inaugurated twelve electric freight locomotives "
                        "along the western industrial corridor on Thursday morning, citing lower "
                        "diesel emissions and faster container turnaround times across regional hubs.\n\n"
                        "Please follow our community guidelines and be respectful when posting comments below.\n\n"
                        "Subscribe to our print edition for full coverage. All rights reserved.\n\n"
                        "Independent logistics analysts reported that rail freight capacity increased by "
                        "eighteen percent during the initial six-month pilot program between coastal ports "
                        "and inland manufacturing depots, helping stabilize regional shipping schedules."
                    ),
                }
            ],
        }
        import json as _json

        html_doc = f"""
        <html>
          <head>
            <script type="application/ld+json">{_json.dumps(jsonld_payload)}</script>
          </head>
          <body>
            <article>
              <p>Loading full interactive article view, please wait a moment.</p>
            </article>
          </body>
        </html>
        """
        mock_resp = Mock()
        mock_resp.status_code = 200
        mock_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
        mock_resp.text = html_doc
        mock_resp.url = "https://timesofindia.example.com/business/rail-corridor"

        with patch("src.scraper.requests.get", return_value=mock_resp):
            article = scrape_article("https://timesofindia.example.com/business/rail-corridor")

        assert article.title == "Central Railway Corridor Expands Electric Freight Fleet"
        assert article.paragraph_count == 2
        assert "Transport ministry officials inaugurated twelve electric freight locomotives" in article.body
        assert "Independent logistics analysts reported" in article.body
        assert "community guidelines" not in article.body.lower()
        assert "be respectful" not in article.body.lower()
        assert "subscribe to" not in article.body.lower()
        assert "all rights reserved" not in article.body.lower()

    def test_timeout_raises_clear_error(self) -> None:
        with patch("src.scraper.requests.get", side_effect=requests.exceptions.Timeout()):
            with pytest.raises(ArticleScrapeError, match="timed out"):
                scrape_article("https://example.com/slow-article", timeout=5)

    def test_connection_error_raises_clear_error(self) -> None:
        with patch("src.scraper.requests.get", side_effect=requests.exceptions.ConnectionError()):
            with pytest.raises(ArticleScrapeError, match="Unable to connect"):
                scrape_article("https://example.com/unreachable")

    @pytest.mark.parametrize("status_code,expected_substr", [(403, "paywalled"), (404, "HTTP 404")])
    def test_http_errors_raise_clear_error(self, status_code: int, expected_substr: str) -> None:
        mock_resp = Mock()
        mock_resp.status_code = status_code
        mock_resp.headers = {"Content-Type": "text/html"}
        mock_resp.text = ""

        with patch("src.scraper.requests.get", return_value=mock_resp):
            with pytest.raises(ArticleScrapeError, match=expected_substr):
                scrape_article("https://example.com/blocked")

    def test_paywalled_and_empty_html_raise_error(self) -> None:
        with pytest.raises(ArticleScrapeError, match="empty HTML"):
            extract_article_from_html("   ")

        paywall_html = """
        <html><body>
          <h1>Exclusive Investigation</h1>
          <p>Subscribe to continue reading this investigative report.</p>
        </body></html>
        """
        with pytest.raises(ArticleScrapeError, match="paywall"):
            extract_article_from_html(paywall_html, url="https://example.com/paywall")


class TestPredictionAndExplainability:
    """Tests for `src.predict` schema, explainability math, and edge cases."""

    def test_missing_model_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_model(tmp_path / "missing.joblib")

    def test_prediction_schema_and_sample_classifications(
        self, trained_demo_artifacts: tuple[Path, Path]
    ) -> None:
        model_path, _ = trained_demo_artifacts

        real_res = predict_article(SAMPLE_REAL_NEWS, model_path=model_path, top_k=6)
        assert isinstance(real_res, PredictionResult)
        assert real_res.label == LABEL_REAL
        assert 0.5 <= real_res.confidence <= 1.0
        assert pytest.approx(sum(real_res.probabilities.values()), rel=1e-5) == 1.0
        assert len(real_res.top_real_features) > 0
        assert all(isinstance(f, FeatureContribution) for f in real_res.top_real_features)
        assert all(f.contribution > 0 and f.direction == LABEL_REAL for f in real_res.top_real_features)

        fake_res = predict_article(SAMPLE_FAKE_NEWS, model_path=model_path, top_k=6)
        assert fake_res.label == LABEL_FAKE
        assert 0.5 <= fake_res.confidence <= 1.0
        assert len(fake_res.top_fake_features) > 0
        assert all(f.contribution < 0 and f.direction == LABEL_FAKE for f in fake_res.top_fake_features)

        as_dict = fake_res.to_dict()
        assert set(as_dict.keys()) >= {
            "label",
            "confidence",
            "probabilities",
            "top_real_features",
            "top_fake_features",
            "top_features",
            "is_low_signal",
            "warning",
        }

    @pytest.mark.parametrize("edge_input", ["", "   ", None, "the and or 1234 !!!"])
    def test_empty_and_stopword_only_edge_cases(
        self, trained_demo_artifacts: tuple[Path, Path], edge_input: str | None
    ) -> None:
        model_path, _ = trained_demo_artifacts
        res = predict_article(edge_input, model_path=model_path)
        assert res.label in {LABEL_REAL, LABEL_FAKE}
        assert res.confidence == 0.5
        assert res.is_low_signal is True
        assert res.warning is not None
        assert res.top_features == []

    def test_very_short_and_oov_text_edge_case(
        self, trained_demo_artifacts: tuple[Path, Path]
    ) -> None:
        model_path, _ = trained_demo_artifacts

        short_res = predict_article("Brief update", model_path=model_path)
        assert short_res.label in {LABEL_REAL, LABEL_FAKE}
        assert short_res.is_low_signal is True
        assert short_res.warning is not None

        oov_res = predict_article("zzzzqqqxxx plughxyzzy", model_path=model_path)
        assert oov_res.label in {LABEL_REAL, LABEL_FAKE}
        assert oov_res.is_low_signal is True
        assert oov_res.top_features == []
        assert oov_res.warning is not None
