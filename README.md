# VeritasAI — Explainable Fake News Text Classifier & URL Auditor

**Live Demo:** [Launch VeritasAI](https://veritas-news-audit.streamlit.app/)

An end-to-end NLP web application built with **Python**, **scikit-learn**, and **Streamlit** that audits news articles and live URLs for linguistic misinformation patterns, backed by word-level explainability and multi-model benchmarking.

![VeritasAI Analyzer Preview](assets/preview-analyzer.png)

## Key Features
* **Direct Text & Live URL Auditing:** Paste any article or submit a live news URL (`requests` + `BeautifulSoup` with web boilerplate filtering) to extract and classify content.
* **Word-Level Explainability (XAI):** Surfaces the top contributing words and bigrams (`TF-IDF × classifier coefficients`) via color-coded attribution pills and a diverging feature-impact bar chart.
* **Data Leakage Prevention:** Automatically strips wire-service datelines (e.g., `WASHINGTON (Reuters) - `) and publisher tags (`Reuters`, `AP`, `CNN`, `Fox News`) via regex during preprocessing so the model generalizes on writing style rather than outlet branding.
* **Multi-Model Benchmarking:** Trains and compares `PassiveAggressiveClassifier` (Calibrated), `LogisticRegression`, and `MultinomialNB` on the same split, automatically saving the top F1-scoring pipeline.
* **Session Audit Log:** Tracks analyzed articles and URLs during a session with verdict history and CSV export.

## Project Structure
```text
├── app.py                  # Streamlit bento-grid web interface
├── assets/
│   ├── styles.css          # Custom editorial theme & responsive layout
│   └── preview-analyzer.png
├── data/                   # Place Kaggle True.csv & Fake.csv here (gitignored)
├── models/                 # Saved pipeline (.joblib) & evaluation metrics (.json)
├── src/
│   ├── config.py           # Paths, hyperparameters, and constants
│   ├── preprocessing.py    # Cleaning, lemmatization, and dateline stripping
│   ├── scraper.py          # Live URL extraction and boilerplate filtering
│   ├── train.py            # Multi-model training, benchmarking, and serialization
│   └── predict.py          # Inference engine and TF-IDF feature attribution
├── tests/
│   └── test_core.py        # pytest suite for preprocessing, inference, and scraper
├── pytest.ini
└── requirements.txt
```

## Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Sub1r/Veritas-ai.git
cd Veritas-ai
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Train the Model
* **Demo Mode (instant setup, no download required):**
  ```bash
  python -m src.train --demo
  ```
* **Full Kaggle Dataset (~44,898 articles):**
  1. Download the [Kaggle Fake and Real News Dataset](https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset).
  2. Place `True.csv` and `Fake.csv` inside the `data/` directory.
  3. Run:
     ```bash
     python -m src.train
     ```

### 3. Run the App & Tests
```bash
pytest -v
streamlit run app.py
```

## Limitations & Future Work
* **Linguistic Style vs. Live Fact-Checking:** As a classical TF-IDF linear classifier, VeritasAI evaluates *writing style* (sensationalism, rhetoric, lexical patterns) rather than real-world factual accuracy. Calmly written, formal-sounding hoaxes can still resemble wire-service reporting and score `REAL`.
* **Domain Shift:** The Kaggle dataset consists primarily of US political and world news. Articles from unrelated domains (such as casual tech-rumor blogs or lifestyle sites) may trigger false positives due to vocabulary differences.
* **Planned Roadmap (v3):** Integrate a live web-search RAG pipeline (`Tavily` / `DuckDuckGo` + LLM structured verification) to cross-reference extracted factual claims against current sources alongside the stylistic classifier.