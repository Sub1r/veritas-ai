"""Text preprocessing and data-leakage prevention for fake news classification.

Provides deterministic cleaning: news-agency dateline and publisher-tag
stripping, HTML unescaping/stripping, URL and email removal, lowercasing,
punctuation/number removal, stopword filtering, and WordNet lemmatization.
"""

from __future__ import annotations

import html
import logging
import re
from functools import lru_cache
from typing import FrozenSet, Iterable, List, Optional

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

logger = logging.getLogger(__name__)

# Data-leakage prevention patterns:
# 1. Leading or inline ALL-CAPS wire datelines paired with an agency tag, e.g.
#    "WASHINGTON (Reuters) - ", "NEW YORK (AP) — ", "(CNN) - "
_DATELINE_PREFIX_RE = re.compile(
    r"(?:(?:^|(?<=[\s\n]))[A-Z][A-Z.,'’\- ]{1,35}\s+)?"
    r"\(\s*(?i:Reuters|AP|Associated\s+Press|CNN|Fox\s+News|BBC(?:\s+News)?|"
    r"Bloomberg|AFP|UPI|MSNBC|NPR|CNBC|NBC\s+News|ABC\s+News|CBS\s+News)\s*\)"
    r"\s*[-–—:]?\s*"
)

# 2. Standalone publisher/wire-service attribution tags (case-sensitive for "AP"
#    to avoid touching lowercase tokens; case-insensitive for named outlets).
_PUBLISHER_TAG_RE = re.compile(
    r"\b(?:(?i:reuters|associated\s+press|cnn|fox\s+news|bbc\s+news|"
    r"bloomberg|breitbart|infowars|msnbc|cnbc)|AP)\b(?:\s*[-–—:]\s*)?"
)

# Precompiled regular expressions for general text normalization
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_APOSTROPHE_RE = re.compile(r"['’`]")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def strip_datelines_and_publishers(text: str) -> str:
    """Remove wire-service datelines and publisher tags to prevent data leakage.

    Why this matters:
        In benchmark corpora such as the Kaggle Fake and Real News dataset,
        nearly all real articles originate from Reuters and begin with a wire
        dateline like ``WASHINGTON (Reuters) - ``, whereas fake articles lack
        those headers or cite partisan outlets. Without stripping datelines and
        publisher identifiers prior to TF-IDF vectorization, a linear model can
        "cheat" by memorizing outlet/city metadata (e.g., ``reuters``, ``ap``,
        ``washington``) instead of learning genuine journalistic vs.
        sensationalist linguistic patterns—causing severe accuracy drops on
        unseen articles from other sources.
    """
    cleaned = _DATELINE_PREFIX_RE.sub(" ", text)
    cleaned = _PUBLISHER_TAG_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


@lru_cache(maxsize=1)
def _load_nltk_resources() -> tuple[FrozenSet[str], Optional[object]]:
    """Load NLTK stopwords and WordNetLemmatizer, downloading if needed.

    Falls back to scikit-learn's built-in English stopwords and identity
    lemmatization if NLTK corpora cannot be downloaded (e.g., offline mode).
    """
    stopwords_set: FrozenSet[str] = frozenset(ENGLISH_STOP_WORDS)
    lemmatizer: Optional[object] = None

    try:
        import nltk
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer

        for resource_path, package_name in (
            ("corpora/stopwords", "stopwords"),
            ("corpora/wordnet", "wordnet"),
            ("corpora/omw-1.4", "omw-1.4"),
        ):
            try:
                nltk.data.find(resource_path)
            except LookupError:
                nltk.download(package_name, quiet=True)

        try:
            nltk_stops = frozenset(stopwords.words("english"))
            stopwords_set = stopwords_set | nltk_stops
        except LookupError:
            logger.warning("NLTK stopwords unavailable; using sklearn stopword list.")

        try:
            wnl = WordNetLemmatizer()
            wnl.lemmatize("tests")
            lemmatizer = wnl
        except LookupError:
            logger.warning("NLTK WordNet unavailable; skipping lemmatization.")
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("Failed to initialize NLTK resources (%s); using fallback.", exc)

    return stopwords_set, lemmatizer


def get_stopwords() -> FrozenSet[str]:
    """Return the combined English stopword set."""
    stopwords_set, _ = _load_nltk_resources()
    return stopwords_set


def _lemmatize_token(token: str, lemmatizer: Optional[object]) -> str:
    """Lemmatize a single lowercase alphabetic token."""
    if lemmatizer is None:
        return token
    lemma = lemmatizer.lemmatize(token, pos="v")
    return lemmatizer.lemmatize(lemma, pos="n")


def clean_text(
    text: Optional[str],
    remove_stopwords: bool = True,
    lemmatize: bool = True,
    strip_leakage: bool = True,
) -> str:
    """Clean and normalize raw news text into space-separated tokens.

    Steps:
    1. Handle None / empty inputs safely.
    2. Decode HTML entities and strip HTML tags.
    3. Remove URLs and email addresses.
    4. Strip news-agency datelines and publisher tags (data-leakage prevention).
    5. Lowercase, strip apostrophes, and remove punctuation/digits.
    6. Filter stopwords and single-character tokens.
    7. Lemmatize remaining tokens when enabled.

    Args:
        text: Raw input headline/article string.
        remove_stopwords: Whether to drop English stopwords.
        lemmatize: Whether to apply WordNet lemmatization.
        strip_leakage: Whether to strip agency datelines and publisher names.

    Returns:
        Normalized string ready for TF-IDF vectorization.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    cleaned = html.unescape(text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    if strip_leakage:
        cleaned = strip_datelines_and_publishers(cleaned)
    cleaned = cleaned.lower()
    cleaned = _APOSTROPHE_RE.sub("", cleaned)
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    stopwords_set, lemmatizer = _load_nltk_resources()
    tokens = cleaned.split()

    result: List[str] = []
    for token in tokens:
        if len(token) <= 1:
            continue
        if remove_stopwords and token in stopwords_set:
            continue
        if lemmatize:
            token = _lemmatize_token(token, lemmatizer)
            if remove_stopwords and token in stopwords_set:
                continue
        result.append(token)

    return " ".join(result)


def preprocess_batch(
    texts: Iterable[Optional[str]],
    remove_stopwords: bool = True,
    lemmatize: bool = True,
    strip_leakage: bool = True,
) -> List[str]:
    """Apply `clean_text` across an iterable of raw documents."""
    return [
        clean_text(
            text,
            remove_stopwords=remove_stopwords,
            lemmatize=lemmatize,
            strip_leakage=strip_leakage,
        )
        for text in texts
    ]
