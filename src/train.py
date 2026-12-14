"""Multi-model training and benchmarking pipeline for the Fake News Text Classifier.

Trains and evaluates three classifiers on the same stratified train/test split
using a shared TF-IDF pipeline:
1. LogisticRegression
2. PassiveAggressiveClassifier (wrapped in CalibratedClassifierCV for probabilities)
3. MultinomialNB

Selects the highest-F1 model, serializes it to ``models/best_model.joblib``,
and exports the full multi-model benchmark suite to ``models/metrics.json``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.config import (
    CLASS_LABELS,
    CV_FOLDS,
    FAKE_CSV_PATH,
    LABEL_FAKE,
    LABEL_REAL,
    LOGREG_PARAMS,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    MULTINOMIAL_NB_PARAMS,
    PAC_PARAMS,
    RANDOM_STATE,
    TEST_SIZE,
    TFIDF_PARAMS,
    TRUE_CSV_PATH,
)
from src.preprocessing import preprocess_batch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_kaggle_dataset(
    true_path: Path = TRUE_CSV_PATH,
    fake_path: Path = FAKE_CSV_PATH,
) -> pd.DataFrame:
    """Load and combine the Kaggle True.csv and Fake.csv news datasets."""
    if not true_path.exists() or not fake_path.exists():
        missing = [str(p) for p in (true_path, fake_path) if not p.exists()]
        raise FileNotFoundError(
            f"Missing dataset file(s): {', '.join(missing)}. "
            "Place True.csv and Fake.csv in data/ or run with --demo."
        )

    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)

    def _combine_fields(df: pd.DataFrame, label: str) -> pd.DataFrame:
        title = df["title"].fillna("") if "title" in df.columns else ""
        body = df["text"].fillna("") if "text" in df.columns else ""
        combined = (title + " " + body).astype(str).str.strip()
        out = pd.DataFrame({"text": combined, "label": label})
        return out[out["text"].str.len() > 0]

    combined_df = pd.concat(
        [_combine_fields(true_df, LABEL_REAL), _combine_fields(fake_df, LABEL_FAKE)],
        ignore_index=True,
    )
    return combined_df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)


def generate_demo_dataset(
    n_samples: int = 600,
    seed: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate a realistic synthetic dataset of real and fake news articles.

    Includes wire-service datelines on real articles so preprocessing's
    data-leakage stripping is exercised end-to-end during demo runs.
    """
    if n_samples < 20:
        raise ValueError("n_samples must be at least 20 for stratified splitting.")

    rng = random.Random(seed)
    n_per_class = n_samples // 2

    real_cities = [
        "WASHINGTON", "NEW YORK", "LONDON", "BRUSSELS", "TOKYO",
        "GENEVA", "OTTAWA", "BERLIN", "SINGAPORE", "CHICAGO",
    ]
    real_agencies = ["Reuters", "AP", "Associated Press", "Bloomberg"]
    real_subjects = [
        "central bank officials", "parliamentary committee members",
        "public health researchers", "municipal transit planners",
        "trade negotiators", "climate scientists", "regulatory economists",
        "hospital administrators", "aviation safety inspectors", "university physicists",
    ]
    real_actions = [
        "released quarterly economic projections",
        "published peer-reviewed clinical findings",
        "approved updated infrastructure funding guidelines",
        "voted to maintain current benchmark interest rates",
        "signed a bilateral semiconductor supply agreement",
        "issued revised grid reliability standards",
        "reported a modest decline in core consumer inflation",
        "submitted annual budget testimony to lawmakers",
        "completed environmental impact assessments",
        "expanded regional vaccination outreach clinics",
    ]
    real_evidence = [
        "according to official minutes released on Wednesday",
        "citing audited figures from the fourth quarter",
        "in a 42-page technical report tabled before the committee",
        "following six months of independent laboratory verification",
        "based on customs and port shipment data compiled this spring",
        "as detailed in a joint press briefing with ministry spokespeople",
    ]
    real_followups = [
        "Analysts noted that market reaction remained measured as bond yields edged slightly lower.",
        "Officials emphasized that implementation timelines will depend on upcoming statutory reviews.",
        "Independent economists cautioned that regional supply bottlenecks could persist through next quarter.",
        "Spokespeople confirmed that public comment periods will remain open for thirty days.",
        "Researchers added that longitudinal follow-up studies are scheduled to conclude next year.",
        "Lawmakers from both parties requested supplemental cost estimates prior to the final floor vote.",
    ]

    fake_hooks = [
        "SHOCKING LEAK:", "BREAKING EXCLUSIVE:", "BOMBSHELL REPORT:",
        "URGENT WARNING:", "EXPOSED AT LAST:", "THEY DELETED THIS:",
        "SECRET MEMO REVEALED:", "WHISTLEBLOWER CONFIRMS:",
    ]
    fake_actors = [
        "globalist elites", "shadowy billionaire cabal", "corrupt tech censors",
        "secret deep-state operatives", "rogue pharmaceutical executives",
        "mainstream media insiders", "unaccountable central planners",
        "hidden foreign syndicates",
    ]
    fake_plots = [
        "putting undetectable microchips into municipal tap water",
        "rigging national voting machines via satellite signals",
        "banning natural herbal cures to protect billion-dollar profits",
        "hiding free-energy patents inside classified underground bunkers",
        "secretly replacing grocery store meat with synthetic mind-control paste",
        "using smartphone weather alerts to track patriotic citizens",
        "printing counterfeit ballots in unmarked warehouses overnight",
        "orchestrating artificial food shortages before the autumn election",
    ]
    fake_proofs = [
        "an anonymous insider who escaped minutes before being silenced",
        "leaked footage that mainstream journalists refuse to broadcast",
        "a deleted social media post shared by frustrated patriots",
        "unnamed sources who claim doctors are furious about the cover-up",
        "secret documents circulating exclusively on encrypted forums",
        "eyewitness rumors that fact-checkers are scrambling to censor",
    ]
    fake_ctas = [
        "Share this immediately before tech giants erase the truth forever!",
        "Wake up and forward this warning to everyone you know tonight!",
        "You won't believe what happens next if citizens ignore this miracle revelation!",
        "Mainstream outlets are terrified you will read this uncensored exposé!",
        "Buy this simple kitchen remedy now because authorities don't want you healthy!",
        "Copy and repost everywhere before the algorithm hides this shocking scandal!",
    ]

    records: List[Dict[str, str]] = []
    seen_texts = set()

    def _add_unique(text: str, label: str) -> None:
        if text not in seen_texts:
            seen_texts.add(text)
            records.append({"text": text, "label": label})

    attempts = 0
    while sum(1 for r in records if r["label"] == LABEL_REAL) < n_per_class and attempts < n_samples * 25:
        attempts += 1
        city = rng.choice(real_cities)
        agency = rng.choice(real_agencies)
        subj = rng.choice(real_subjects)
        act1 = rng.choice(real_actions)
        act2 = rng.choice(real_actions)
        ev = rng.choice(real_evidence)
        fu = rng.choice(real_followups)
        pct = rng.randint(1, 9)
        year = rng.choice([2024, 2025, 2026])
        headline = f"{subj.title()} {act1} amid {pct} percent shift in {year} outlook"
        body = (
            f"{city} ({agency}) - {subj.capitalize()} {act1} on Tuesday, {ev}. "
            f"In a related briefing, regulators also {act2}. {fu}"
        )
        _add_unique(f"{headline}. {body}", LABEL_REAL)

    attempts = 0
    while sum(1 for r in records if r["label"] == LABEL_FAKE) < n_per_class and attempts < n_samples * 25:
        attempts += 1
        hook = rng.choice(fake_hooks)
        actor = rng.choice(fake_actors)
        plot = rng.choice(fake_plots)
        proof = rng.choice(fake_proofs)
        cta = rng.choice(fake_ctas)
        mult = rng.choice(["100%", "1000%", "MASSIVE", "TOTAL"])
        headline = f"{hook} {actor.title()} caught {plot}!!"
        body = (
            f"EXPOSED! {actor.capitalize()} are allegedly {plot}, according to {proof}. "
            f"Insiders warn of a {mult} cover-up that elites are desperate to hide from the public. "
            f"{cta}"
        )
        _add_unique(f"{headline} {body}", LABEL_FAKE)

    df = pd.DataFrame(records)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_training_data(demo: bool = False) -> Tuple[pd.DataFrame, str]:
    """Load training data either from Kaggle CSVs or synthetic demo generator."""
    if demo:
        logger.info("Generating synthetic demo dataset (--demo mode)...")
        return generate_demo_dataset(), "synthetic_demo"

    if TRUE_CSV_PATH.exists() and FAKE_CSV_PATH.exists():
        logger.info("Loading Kaggle dataset from %s and %s...", TRUE_CSV_PATH, FAKE_CSV_PATH)
        return load_kaggle_dataset(), "kaggle_csv"

    raise FileNotFoundError(
        f"Kaggle CSV files not found at {TRUE_CSV_PATH} and {FAKE_CSV_PATH}. "
        "Run `python -m src.train --demo` to train with the synthetic demo dataset."
    )


def _build_logreg() -> LogisticRegression:
    """Build LogisticRegression cleanly across scikit-learn 1.5–1.10+."""
    kwargs = dict(LOGREG_PARAMS)
    sig_params = inspect.signature(LogisticRegression.__init__).parameters
    if "alpha" in sig_params and "C" in kwargs:
        c_val = float(kwargs.pop("C"))
        kwargs["alpha"] = round(1.0 / c_val, 6)
    return LogisticRegression(**kwargs)


def _build_calibrated_passive_aggressive() -> CalibratedClassifierCV:
    """Build a probability-calibrated Passive-Aggressive classifier.

    Uses ``PassiveAggressiveClassifier`` on scikit-learn < 1.10 and its
    official ``SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1")``
    equivalent on scikit-learn >= 1.10, wrapped in ``CalibratedClassifierCV``
    so ``predict_proba`` is available.
    """
    try:
        from sklearn.linear_model import PassiveAggressiveClassifier  # type: ignore[attr-defined]

        base_estimator: Any = PassiveAggressiveClassifier(**PAC_PARAMS)
    except ImportError:
        base_estimator = SGDClassifier(
            loss="hinge",
            penalty=None,
            learning_rate="pa1",
            eta0=1.0,
            max_iter=int(PAC_PARAMS["max_iter"]),
            tol=1e-3,
            class_weight=PAC_PARAMS["class_weight"],
            random_state=int(PAC_PARAMS["random_state"]),
        )

    return CalibratedClassifierCV(estimator=base_estimator, method="sigmoid", cv=3)


def _build_multinomial_nb() -> MultinomialNB:
    """Build Multinomial Naive Bayes classifier."""
    return MultinomialNB(**MULTINOMIAL_NB_PARAMS)


def get_candidate_models() -> List[Tuple[str, Callable[[], Any]]]:
    """Return ordered list of (display_name, estimator_factory) candidates."""
    return [
        ("LogisticRegression", _build_logreg),
        ("PassiveAggressiveClassifier (Calibrated)", _build_calibrated_passive_aggressive),
        ("MultinomialNB", _build_multinomial_nb),
    ]


def build_pipeline(classifier: Any) -> Pipeline:
    """Create a scikit-learn TF-IDF + classifier pipeline."""
    return Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(**TFIDF_PARAMS)),
            ("clf", classifier),
        ]
    )


def _evaluate_candidate(
    model_name: str,
    estimator_factory: Callable[[], Any],
    X_train: List[str],
    y_train: List[str],
    X_test: List[str],
    y_test: List[str],
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Run CV + holdout evaluation for one candidate classifier."""
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_pipeline = build_pipeline(estimator_factory())
    cv_results = cross_validate(
        cv_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=["accuracy", "f1_weighted"],
        n_jobs=1,
    )

    pipeline = build_pipeline(estimator_factory())
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)

    classes = [str(c) for c in pipeline.named_steps["clf"].classes_]
    real_idx = classes.index(LABEL_REAL)
    y_test_bin = [1 if lbl == LABEL_REAL else 0 for lbl in y_test]

    cm = confusion_matrix(y_test, y_pred, labels=list(CLASS_LABELS))

    metrics = {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(
            float(precision_score(y_test, y_pred, pos_label=LABEL_REAL, zero_division=0)),
            4,
        ),
        "recall": round(
            float(recall_score(y_test, y_pred, pos_label=LABEL_REAL, zero_division=0)),
            4,
        ),
        "f1_score": round(
            float(f1_score(y_test, y_pred, pos_label=LABEL_REAL, zero_division=0)),
            4,
        ),
        "roc_auc": round(float(roc_auc_score(y_test_bin, y_proba[:, real_idx])), 4),
        "cv_accuracy_mean": round(float(np.mean(cv_results["test_accuracy"])), 4),
        "cv_accuracy_std": round(float(np.std(cv_results["test_accuracy"])), 4),
        "cv_f1_mean": round(float(np.mean(cv_results["test_f1_weighted"])), 4),
        "confusion_matrix": {
            "labels": list(CLASS_LABELS),
            "matrix": cm.tolist(),
        },
        "is_best": False,
    }
    return pipeline, metrics


def train_and_evaluate(
    demo: bool = False,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> Dict[str, Any]:
    """Train and benchmark all candidate models, saving the best by F1-score."""
    df, dataset_source = load_training_data(demo=demo)
    logger.info("Loaded %d articles (%s).", len(df), dataset_source)

    logger.info("Preprocessing corpus with dateline & publisher leakage stripping...")
    cleaned_texts = preprocess_batch(df["text"].tolist())
    labels = df["label"].tolist()

    valid_pairs = [(txt, lbl) for txt, lbl in zip(cleaned_texts, labels) if txt]
    if len(valid_pairs) < 20:
        raise ValueError("Insufficient non-empty documents after preprocessing.")

    X_clean = [txt for txt, _ in valid_pairs]
    y_clean = [lbl for _, lbl in valid_pairs]

    X_train, X_test, y_train, y_test = train_test_split(
        X_clean,
        y_clean,
        test_size=TEST_SIZE,
        stratify=y_clean,
        random_state=RANDOM_STATE,
    )

    fitted_pipelines: Dict[str, Pipeline] = {}
    model_benchmarks: Dict[str, Dict[str, Any]] = {}

    for model_name, factory in get_candidate_models():
        logger.info("Benchmarking %s...", model_name)
        pipe, model_metrics = _evaluate_candidate(
            model_name=model_name,
            estimator_factory=factory,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )
        fitted_pipelines[model_name] = pipe
        model_benchmarks[model_name] = model_metrics
        logger.info(
            "  %s | Acc: %.4f | Prec: %.4f | Rec: %.4f | F1: %.4f | CV Acc: %.4f",
            model_name,
            model_metrics["accuracy"],
            model_metrics["precision"],
            model_metrics["recall"],
            model_metrics["f1_score"],
            model_metrics["cv_accuracy_mean"],
        )

    # Select best model by holdout F1-score (breaking ties by CV F1, ROC-AUC, accuracy)
    best_model_name = max(
        model_benchmarks.keys(),
        key=lambda name: (
            model_benchmarks[name]["f1_score"],
            model_benchmarks[name]["cv_f1_mean"],
            model_benchmarks[name]["roc_auc"],
            model_benchmarks[name]["accuracy"],
        ),
    )
    model_benchmarks[best_model_name]["is_best"] = True

    best_pipeline = fitted_pipelines[best_model_name]
    best_metrics = model_benchmarks[best_model_name]
    vocab_size = len(best_pipeline.named_steps["tfidf"].vocabulary_)

    summary_metrics: Dict[str, Any] = {
        "dataset_source": dataset_source,
        "best_model_name": best_model_name,
        "selection_metric": "f1_score",
        "algorithm": f"TF-IDF + {best_model_name}",
        "leakage_prevention": True,
        "total_samples": len(X_clean),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "vocabulary_size": int(vocab_size),
        "ngram_range": list(TFIDF_PARAMS["ngram_range"]),
        "cv_folds": CV_FOLDS,
        # Top-level winning model metrics
        "accuracy": best_metrics["accuracy"],
        "precision": best_metrics["precision"],
        "recall": best_metrics["recall"],
        "f1_score": best_metrics["f1_score"],
        "roc_auc": best_metrics["roc_auc"],
        "cv_accuracy_mean": best_metrics["cv_accuracy_mean"],
        "cv_accuracy_std": best_metrics["cv_accuracy_std"],
        "cv_f1_mean": best_metrics["cv_f1_mean"],
        "confusion_matrix": best_metrics["confusion_matrix"],
        # Full multi-model benchmark table
        "models": model_benchmarks,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, model_path)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=2)

    logger.info("Selected winning model: %s (F1=%.4f)", best_model_name, best_metrics["f1_score"])
    logger.info("Saved winning model to %s", model_path)
    logger.info("Saved benchmark metrics to %s", metrics_path)
    return summary_metrics


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the training script."""
    parser = argparse.ArgumentParser(description="Train and benchmark Fake News classifiers.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Train using a generated synthetic demo dataset (no Kaggle CSVs required).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entrypoint."""
    args = parse_args(argv)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train_and_evaluate(demo=args.demo)


if __name__ == "__main__":
    main()
