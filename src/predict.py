"""Inference and explainability module for the Fake News Text Classifier."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from src.config import (
    DEFAULT_TOP_K,
    LABEL_FAKE,
    LABEL_REAL,
    METRICS_PATH,
    MIN_TEXT_LENGTH_WARN,
    MODEL_PATH,
)
from src.preprocessing import clean_text


@dataclass(frozen=True)
class FeatureContribution:
    """Single word or n-gram contribution toward REAL or FAKE."""

    term: str
    tfidf_score: float
    coefficient: float
    contribution: float  # Positive pushes toward REAL; negative pushes toward FAKE
    direction: str  # "REAL" or "FAKE"

    @property
    def magnitude(self) -> float:
        """Absolute impact magnitude of this feature."""
        return abs(self.contribution)

    def to_dict(self) -> Dict[str, Any]:
        """Convert contribution to a JSON-serializable dictionary."""
        data = asdict(self)
        data["magnitude"] = self.magnitude
        return data


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output with probability breakdown and explanations."""

    label: str
    confidence: float
    probabilities: Dict[str, float]
    top_real_features: List[FeatureContribution]
    top_fake_features: List[FeatureContribution]
    top_features: List[FeatureContribution]
    cleaned_text: str
    is_low_signal: bool = False
    warning: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert prediction result to a plain dictionary."""
        return {
            "label": self.label,
            "confidence": self.confidence,
            "probabilities": dict(self.probabilities),
            "top_real_features": [f.to_dict() for f in self.top_real_features],
            "top_fake_features": [f.to_dict() for f in self.top_fake_features],
            "top_features": [f.to_dict() for f in self.top_features],
            "cleaned_text": self.cleaned_text,
            "is_low_signal": self.is_low_signal,
            "warning": self.warning,
        }


@lru_cache(maxsize=4)
def _load_cached_pipeline(model_path_str: str, mtime_ns: int) -> Pipeline:
    """Load and cache the serialized scikit-learn pipeline keyed by file mtime."""
    del mtime_ns  # Used solely to invalidate cache when model file is retrained
    return joblib.load(model_path_str)


def load_model(model_path: Path = MODEL_PATH) -> Pipeline:
    """Load the trained classification pipeline from disk.

    Raises:
        FileNotFoundError: If the serialized model file does not exist.
    """
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. "
            "Run `python -m src.train --demo` first."
        )
    stat = model_path.stat()
    return _load_cached_pipeline(str(model_path.resolve()), stat.st_mtime_ns)


def load_metrics(metrics_path: Path = METRICS_PATH) -> Optional[Dict[str, Any]]:
    """Load saved evaluation metrics JSON if present, else return None."""
    if not metrics_path.exists():
        return None
    with metrics_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def extract_linear_weights(clf: Any, classes: List[str]) -> np.ndarray:
    """Extract per-feature directional weights oriented toward LABEL_REAL.

    Supports:
    - Linear models with ``coef_`` (LogisticRegression, PassiveAggressiveClassifier, SGDClassifier)
    - ``CalibratedClassifierCV`` wrapping a linear model
    - ``MultinomialNB`` via log-probability ratios ``log P(x|REAL) - log P(x|FAKE)``
    """
    if len(classes) != 2 or LABEL_REAL not in classes or LABEL_FAKE not in classes:
        raise ValueError(f"Unexpected classifier classes: {classes}")

    real_idx = classes.index(LABEL_REAL)
    fake_idx = classes.index(LABEL_FAKE)
    real_sign = 1.0 if real_idx == 1 else -1.0

    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_[0], dtype=float) * real_sign

    if hasattr(clf, "calibrated_classifiers_"):
        fold_coefs: List[np.ndarray] = []
        for cal_clf in clf.calibrated_classifiers_:
            inner = getattr(cal_clf, "estimator", None) or getattr(cal_clf, "base_estimator", None)
            if inner is not None and hasattr(inner, "coef_"):
                fold_coefs.append(np.asarray(inner.coef_[0], dtype=float))
        if fold_coefs:
            return np.mean(fold_coefs, axis=0) * real_sign

    if hasattr(clf, "feature_log_prob_"):
        log_probs = np.asarray(clf.feature_log_prob_, dtype=float)
        return log_probs[real_idx] - log_probs[fake_idx]

    raise TypeError(f"Unsupported classifier type for explainability: {type(clf).__name__}")


def predict_article(
    text: Optional[str],
    model_path: Path = MODEL_PATH,
    top_k: int = DEFAULT_TOP_K,
) -> PredictionResult:
    """Predict whether an article is REAL or FAKE and explain the top contributing terms.

    Contribution for each active n-gram i is calculated as:
        contribution_i = tfidf_score_i * feature_weight_i
    where positive values push the prediction toward REAL and negative values
    push the prediction toward FAKE.
    """
    pipeline = load_model(model_path)
    raw_text = "" if text is None else str(text)
    cleaned = clean_text(raw_text)

    if not cleaned:
        return PredictionResult(
            label=LABEL_FAKE,
            confidence=0.5,
            probabilities={LABEL_FAKE: 0.5, LABEL_REAL: 0.5},
            top_real_features=[],
            top_fake_features=[],
            top_features=[],
            cleaned_text="",
            is_low_signal=True,
            warning="Input contains no analyzable terms after preprocessing.",
        )

    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]

    X_vec = tfidf.transform([cleaned])
    proba = clf.predict_proba(X_vec)[0]
    classes = [str(c) for c in clf.classes_]
    probabilities = {cls: float(p) for cls, p in zip(classes, proba)}

    predicted_idx = int(np.argmax(proba))
    label = classes[predicted_idx]
    confidence = float(proba[predicted_idx])

    feature_names = tfidf.get_feature_names_out()
    weights = extract_linear_weights(clf, classes)
    coo = X_vec.tocoo()

    contributions: List[FeatureContribution] = []
    for col, tfidf_val in zip(coo.col, coo.data):
        coef_val = float(weights[col])
        contrib = float(tfidf_val) * coef_val
        if contrib == 0.0:
            continue
        direction = LABEL_REAL if contrib > 0 else LABEL_FAKE
        contributions.append(
            FeatureContribution(
                term=str(feature_names[col]),
                tfidf_score=float(tfidf_val),
                coefficient=coef_val,
                contribution=contrib,
                direction=direction,
            )
        )

    top_real = sorted(
        (c for c in contributions if c.contribution > 0),
        key=lambda c: c.contribution,
        reverse=True,
    )[:top_k]

    top_fake = sorted(
        (c for c in contributions if c.contribution < 0),
        key=lambda c: c.magnitude,
        reverse=True,
    )[:top_k]

    top_overall = sorted(
        contributions,
        key=lambda c: c.magnitude,
        reverse=True,
    )[: max(top_k, 8)]

    warning: Optional[str] = None
    is_low_signal = False
    if len(contributions) == 0:
        is_low_signal = True
        warning = "None of the input words matched the trained vocabulary; prediction reflects baseline prior."
    elif len(raw_text.strip()) < MIN_TEXT_LENGTH_WARN or len(cleaned.split()) < 4:
        is_low_signal = True
        warning = "Very short input text; longer headline + article excerpts produce more reliable predictions."

    return PredictionResult(
        label=label,
        confidence=confidence,
        probabilities=probabilities,
        top_real_features=top_real,
        top_fake_features=top_fake,
        top_features=top_overall,
        cleaned_text=cleaned,
        is_low_signal=is_low_signal,
        warning=warning,
    )
