"""Configuration paths, model hyperparameters, and application constants."""

from pathlib import Path
from typing import Dict, Tuple

# Directory structure
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
MODELS_DIR: Path = BASE_DIR / "models"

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

# Explainability & scraping defaults
DEFAULT_TOP_K: int = 6
SCRAPER_TIMEOUT_SECONDS: int = 10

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
    "SHOCKING LEAK: Secret Global Cabal Caught Putting Microchips Inside Everyday "
    "Tap Water To Control Voters!!\n\n"
    "BREAKING EXCLUSIVE! You won't believe what mainstream media is hiding from "
    "patriots tonight!! An anonymous insider just exposed a massive secret plot "
    "where billionaire elites are allegedly dumping undetectable nano-trackers "
    "into municipal water supplies before the upcoming election. Doctors are "
    "furious and say this miracle herbal detox is the ONLY cure they don't want "
    "you to know about! Share this immediately before tech censors delete the "
    "truth forever!!!"
)
