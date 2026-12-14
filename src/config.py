"""Configuration paths, model hyperparameters, multi-LLM keys, and constants."""

import os
from pathlib import Path
from typing import Dict, Optional, Tuple

from dotenv import load_dotenv

# Directory structure
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"

# Load local environment variables from .env if present
load_dotenv(BASE_DIR / ".env")

# Dataset paths (Kaggle Fake and Real News dataset)
TRUE_CSV_PATH: Path = DATA_DIR / "True.csv"
FAKE_CSV_PATH: Path = DATA_DIR / "Fake.csv"

# Serialized model and metrics paths
MODEL_PATH: Path = MODELS_DIR / "best_model.joblib"
METRICS_PATH: Path = MODELS_DIR / "metrics.json"

# Target labels
LABEL_FAKE: str = "FAKE"
LABEL_REAL: str = "REAL"
CLASS_LABELS: Tuple[str, str] = (LABEL_FAKE, LABEL_REAL)

# Reproducibility and split settings
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5
MIN_TEXT_LENGTH_WARN: int = 20

# TF-IDF Vectorizer hyperparameters
TFIDF_PARAMS: Dict[str, object] = {
    "max_features": 15000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
}

# Classifier hyperparameters
LOGREG_PARAMS: Dict[str, object] = {
    "C": 1.5,
    "max_iter": 1000,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "solver": "lbfgs",
}

PAC_PARAMS: Dict[str, object] = {
    "C": 0.5,
    "max_iter": 1000,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
}

MULTINOMIAL_NB_PARAMS: Dict[str, object] = {
    "alpha": 0.5,
}

# Explainability, scraping, & Live Web RAG defaults
DEFAULT_TOP_K: int = 6
SCRAPER_TIMEOUT_SECONDS: int = 10
MAX_SEARCH_RESULTS: int = 6

GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_FALLBACK_MODEL: str = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.8-flash")
DEFAULT_LLM_PROVIDER: str = "Google Gemini"

LLM_PROVIDERS: Dict[str, Dict[str, str]] = {
    "Google Gemini": {
        "env_var": "GEMINI_API_KEY",
        "model": GEMINI_MODEL,
        "endpoint": "google-genai",
        "placeholder": "AIza...",
    },
    "OpenAI": {
        "env_var": "OPENAI_API_KEY",
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "endpoint": "https://api.openai.com/v1/chat/completions",
        "placeholder": "sk-...",
    },
    "Anthropic Claude": {
        "env_var": "ANTHROPIC_API_KEY",
        "model": os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"),
        "endpoint": "https://api.anthropic.com/v1/messages",
        "placeholder": "sk-ant-...",
    },
    "Groq (Fast Llama 3.3)": {
        "env_var": "GROQ_API_KEY",
        "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        "endpoint": "https://api.groq.com/openai/v1/chat/completions",
        "placeholder": "gsk_...",
    },
}


def get_llm_api_key(
    provider: str = DEFAULT_LLM_PROVIDER,
    session_key: Optional[str] = None,
) -> Optional[str]:
    """Resolve API key for the chosen LLM provider in priority order.

    Order:
    1. Explicitly passed ``session_key`` (or matching Streamlit session state key).
    2. ``st.secrets.get(env_var)`` (safely guarded).
    3. ``os.getenv(env_var)``.
    """
    provider_meta = LLM_PROVIDERS.get(provider)
    if provider_meta is None:
        return None
    env_var = provider_meta["env_var"]

    if session_key and session_key.strip():
        return session_key.strip()

    try:
        import streamlit as st

        try:
            per_provider = st.session_state.get("user_api_keys")
            if isinstance(per_provider, dict):
                sess_provider_val = per_provider.get(provider)
                if isinstance(sess_provider_val, str) and sess_provider_val.strip():
                    return sess_provider_val.strip()

            if st.session_state.get("selected_llm_provider") == provider:
                active_val = st.session_state.get("user_llm_api_key")
                if isinstance(active_val, str) and active_val.strip():
                    return active_val.strip()

            if provider == "Google Gemini":
                legacy_val = st.session_state.get("user_gemini_api_key")
                if isinstance(legacy_val, str) and legacy_val.strip():
                    return legacy_val.strip()
        except Exception:
            pass

        try:
            secret_val = st.secrets.get(env_var)
            if isinstance(secret_val, str) and secret_val.strip():
                return secret_val.strip()
        except Exception:
            pass
    except Exception:
        pass

    env_val = os.getenv(env_var)
    if env_val and env_val.strip():
        return env_val.strip()
    return None


def get_gemini_api_key(session_key: Optional[str] = None) -> Optional[str]:
    """Backward-compatible helper resolving ``GEMINI_API_KEY``."""
    return get_llm_api_key(provider="Google Gemini", session_key=session_key)


# Sample articles for interactive UI demonstration
SAMPLE_REAL_NEWS: str = (
    "Federal Reserve Holds Benchmark Interest Rate Steady Amid Cooling Inflation\n\n"
    "WASHINGTON (Reuters) - The Federal Reserve voted on Wednesday to keep its "
    "benchmark overnight interest rate unchanged in the current target range, "
    "citing steady labor market conditions and a gradual moderation in consumer "
    "price increases over the past two quarters. According to official minutes "
    "released after the two-day policy meeting, policymakers emphasized that future "
    "rate adjustments will depend on incoming economic data, including payroll "
    "figures and core inflation readings from the Commerce Department. Treasury "
    "yields edged lower following the press conference as analysts reviewed the "
    "updated quarterly economic projections."
)

SAMPLE_FAKE_NEWS: str = (
    "URGENT WARNING: IRS Announces Mandatory $750 Digital Wallet Tax On Every "
    "Venmo And CashApp Transfer Starting Monday!!\n\n"
    "BREAKING EXCLUSIVE! You won't believe what mainstream media is hiding from "
    "Americans tonight!! According to leaked internal memos circulating online, "
    "federal officials secretly approved an immediate $750 per-transaction "
    "digital wallet fee on all Venmo, CashApp, and Zelle users starting next "
    "Monday unless citizens opt out through a private portal before midnight. "
    "Economists are furious and insiders warn this massive secret tax grab is "
    "the ONLY phase before physical cash is banned forever! Share this "
    "immediately before tech censors delete the truth!"
)
