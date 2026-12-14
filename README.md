# VeritasAI — Hybrid RAG Fact-Checker & Explainable NLP News Auditor

**Live Demo:** [Launch VeritasAI](https://veritas-news-audit.streamlit.app/)

An end-to-end **Dual-Engine AI & NLP misinformation auditing platform** built with **Python**, **scikit-learn**, **Google GenAI / Multi-LLM RAG**, and **Streamlit**. VeritasAI pairs an offline explainable writing-style classifier with a live web-search Retrieval-Augmented Generation (RAG) fact-checker to catch both sensationalist clickbait and calmly written hoaxes.

![VeritasAI Analyzer Preview](assets/preview-analyzer.png)

## Dual-Engine Architecture (v3.0)

1. **Engine 1 — Offline Stylistic NLP Audit:** Evaluates writing style, sensationalism, and rhetorical patterns using a TF-IDF + Calibrated `PassiveAggressiveClassifier` trained on ~44,900 news articles with dateline leakage stripping and word-level attribution.
2. **Engine 2 — Live Web-Search RAG Fact-Checker:** Extracts core factual claims, retrieves live news reporting via DuckDuckGo (`ddgs`) with redirect unwrapping and relevance filtering, and cross-verifies claims using structured Pydantic JSON synthesis across multiple LLM providers.
3. **Unified Credibility Verdict:** Reconciles both engines into a single decision banner—automatically flagging **Formal Tone Alerts** (calmly written hoaxes contradicted by live web sources) and **Atypical Style Alerts** (verified real news written with unusual headline phrasing).

## Key Features

* **Direct Text & Live URL Auditing:** Paste any article or submit a live news URL (`requests` + `BeautifulSoup` + JSON-LD `articleBody` fallback) to extract full article text while filtering out web and comment boilerplate.
* **Multi-Provider LLM RAG Support:** Supports **Google Gemini** (`gemini-3.5-flash-lite`), **OpenAI** (`gpt-4o-mini`), **Anthropic Claude** (`claude-3-5-haiku-latest`), and **Groq** (`llama-3.3-70b-versatile`) with a graceful **Search-Only Fallback** mode when no API key is configured.
* **Word-Level Explainability (XAI):** Surfaces top contributing words and bigrams (`TF-IDF × classifier coefficients`) via color-coded attribution pills and a diverging feature-impact bar chart.
* **Data Leakage Prevention:** Automatically strips wire-service datelines (e.g., `WASHINGTON (Reuters) - `) and outlet tags (`Reuters`, `AP`, `CNN`, `Fox News`) via regex during preprocessing so the classifier learns linguistic patterns rather than publisher branding.
* **Multi-Model Benchmarking:** Trains and compares `PassiveAggressiveClassifier` (Calibrated), `LogisticRegression`, and `MultinomialNB` on the same split, automatically deploying the top F1-scoring pipeline.
* **Session Audit Log:** Tracks unified verdicts, stylistic scores, and RAG fact-check outcomes during a session with CSV export.

## Project Structure

```text
├── app.py                     # Streamlit bento-grid web interface (v3.0 Hybrid RAG)
├── assets/
│   ├── styles.css             # Custom slate-navy & warm editorial bento theme
│   └── preview-analyzer.png
├── data/                      # Place Kaggle True.csv & Fake.csv here (gitignored)
├── models/                    # Saved pipeline (.joblib) & evaluation metrics (.json)
├── src/
│   ├── config.py              # Paths, hyperparameters, and multi-LLM key resolution
│   ├── preprocessing.py       # Cleaning, lemmatization, and dateline stripping
│   ├── scraper.py             # Live URL + JSON-LD extraction and boilerplate filtering
│   ├── fact_checker.py        # Live web search (ddgs) & structured Pydantic RAG verifier
│   ├── train.py               # Multi-model training, benchmarking, and serialization
│   └── predict.py             # Inference engine and TF-IDF feature attribution
├── tests/
│   ├── test_core.py           # pytest suite for preprocessing, inference, and scraper
│   └── test_fact_checker.py   # pytest suite for RAG retrieval, URL unwrapping, and LLMs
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

### 2. Configure API Keys (Optional for Full AI Synthesis)

VeritasAI runs offline stylistic audits and live web source retrieval out of the box. To enable full AI claim-by-claim RAG synthesis, create a `.env` file in the project root (or enter a key directly in the app's **API Key Settings** panel):

```env
GEMINI_API_KEY=your_gemini_api_key_here
# Optional alternative providers:
# OPENAI_API_KEY=your_openai_api_key_here
# ANTHROPIC_API_KEY=your_anthropic_api_key_here
# GROQ_API_KEY=your_groq_api_key_here
```

### 3. Train the Stylistic Model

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

### 4. Run Tests & Launch the App

```bash
pytest -v
streamlit run app.py
```

## Limitations & Future Work

* **Stylistic Domain Scope:** The offline TF-IDF model was trained primarily on 2016–2017 US political and world news; modern international headlines or short snippets (`< 60` words) may trigger atypical style scores, which is why the v3.0 Hybrid RAG engine prioritizes live web evidence in the unified verdict.
* **Search Latency & Rate Limits:** Live web search and structured LLM verification depend on external search availability and API response times.
* **Planned Roadmap (v4):** Add domain-reputation scoring, archived snapshot lookups, and support for local Ollama models for 100% self-hosted RAG verification.