"""VeritasAI — Editorial Bento-Grid Streamlit Dashboard for Fake News Auditing."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    DEFAULT_LLM_PROVIDER,
    LABEL_FAKE,
    LABEL_REAL,
    LLM_PROVIDERS,
    METRICS_PATH,
    MODEL_PATH,
    SAMPLE_FAKE_NEWS,
    SAMPLE_REAL_NEWS,
    get_llm_api_key,
)
from src.fact_checker import (
    FactCheckReport,
    is_valid_http_url,
    search_live_evidence,
    verify_claims_with_rag,
)
from src.predict import FeatureContribution, PredictionResult, load_metrics, predict_article
from src.preprocessing import strip_datelines_and_publishers
from src.scraper import ArticleScrapeError, ScrapedArticle, scrape_article

st.set_page_config(
    page_title="VeritasAI | Misinformation Audit Radar",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NAV_ITEMS = ("Analyzer", "URL Scanner", "Benchmarks", "History")
CSS_PATH = Path(__file__).resolve().parent / "assets" / "styles.css"


def _inject_styles() -> None:
    """Load and inject custom editorial bento-grid CSS from assets/styles.css."""
    if CSS_PATH.exists():
        css_text = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def _init_session_state() -> None:
    """Initialize Streamlit session state keys cleanly."""
    defaults: Dict[str, Any] = {
        "active_tab": "Analyzer",
        "article_text": "",
        "article_url": "",
        "text_result": None,
        "text_rag_report": None,
        "text_raw": "",
        "url_result": None,
        "url_rag_report": None,
        "url_scraped": None,
        "enable_rag_text": True,
        "enable_rag_url": True,
        "selected_llm_provider": DEFAULT_LLM_PROVIDER,
        "user_api_keys": {},
        "analysis_history": [],
        "trigger_text_analysis": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _set_tab(tab_name: str) -> None:
    st.session_state["active_tab"] = tab_name


def _load_real_sample() -> None:
    st.session_state["article_text"] = SAMPLE_REAL_NEWS
    st.session_state["trigger_text_analysis"] = True


def _load_fake_sample() -> None:
    st.session_state["article_text"] = SAMPLE_FAKE_NEWS
    st.session_state["trigger_text_analysis"] = True


def _clear_text_input() -> None:
    st.session_state["article_text"] = ""
    st.session_state["text_result"] = None
    st.session_state["text_rag_report"] = None
    st.session_state["text_raw"] = ""
    st.session_state["trigger_text_analysis"] = False


def _clear_url_input() -> None:
    st.session_state["article_url"] = ""
    st.session_state["url_result"] = None
    st.session_state["url_rag_report"] = None
    st.session_state["url_scraped"] = None


def _clear_history() -> None:
    st.session_state["analysis_history"] = []


def _short_model_label(raw_name: str) -> str:
    """Shorten classifier names cleanly for compact UI badges."""
    mapping = {
        "LogisticRegression": "Logistic Regression",
        "PassiveAggressiveClassifier (Calibrated)": "Passive-Aggressive",
        "MultinomialNB": "Multinomial NB",
    }
    return mapping.get(raw_name, raw_name)


def _extract_domain(url: str) -> str:
    """Return clean hostname from a URL or fallback label."""
    try:
        netloc = urlparse((url or "").strip()).netloc
        return netloc.removeprefix("www.") if netloc else "No URL loaded"
    except Exception:
        return "No URL loaded"


def _derive_headline_and_body(raw_text: str) -> tuple[str, str]:
    """Split pasted text into an inferred headline and body for display."""
    lines = [ln.strip() for ln in (raw_text or "").strip().splitlines() if ln.strip()]
    if not lines:
        return "Untitled Excerpt", ""
    if len(lines) == 1:
        text = lines[0]
        headline = text[:110] + ("..." if len(text) > 110 else "")
        return headline, text
    return lines[0], "\n\n".join(lines[1:])


def _safe_http_url(url: str) -> str:
    """Allow only http/https URLs inside rendered anchor href attributes."""
    try:
        parsed = urlparse((url or "").strip())
        if parsed.scheme in {"http", "https"} and parsed.netloc:
            return url.strip()
    except Exception:
        pass
    return "#"


def _compute_unified_verdict(
    stylistic_result: PredictionResult,
    rag_report: Optional[FactCheckReport],
) -> tuple[str, str, str, str]:
    """Derive unified credibility verdict, subtitle, CSS variant, and icon."""
    if (
        rag_report is not None
        and rag_report.mode == "FULL_RAG"
        and rag_report.overall_verdict == "VERIFIED"
    ):
        if stylistic_result.label == LABEL_FAKE:
            subtitle = (
                "Confirmed by live news sources (offline style model flagged atypical headline phrasing)."
            )
        else:
            subtitle = (
                "Corroborated by live web reporting and aligned with standard journalistic style."
            )
        return "VERIFIED FACTUAL NEWS", subtitle, "unified-verified", "✓"

    if (
        rag_report is not None
        and rag_report.mode == "FULL_RAG"
        and rag_report.overall_verdict in {"FALSE", "MISLEADING"}
    ):
        if stylistic_result.label == LABEL_REAL:
            subtitle = (
                "Written in a calm journalistic tone, but contradicted by live web evidence."
            )
        else:
            subtitle = (
                "Live web evidence contradicts or flags this claim as misleading."
            )
        return "FALSE / DEBUNKED CLAIM", subtitle, "unified-false", "⚠"

    style_label = (
        "Standard Journalistic Style"
        if stylistic_result.label == LABEL_REAL
        else "Atypical / Sensational Style"
    )
    subtitle = (
        f"Offline NLP style assessment: {style_label} ({stylistic_result.confidence * 100:.1f}%). "
        "Live factual verification is inconclusive or disabled — verify claims against primary sources."
    )
    return "STYLISTIC ASSESSMENT ONLY", subtitle, "unified-stylistic", "◌"


def _render_unified_verdict_banner(
    stylistic_result: Optional[PredictionResult],
    rag_report: Optional[FactCheckReport],
) -> None:
    """Render high-visibility FINAL CREDIBILITY VERDICT banner above the 2-column row."""
    if stylistic_result is None:
        return

    verdict_title, subtitle, variant_cls, icon = _compute_unified_verdict(
        stylistic_result, rag_report
    )
    rag_pill = (
        f"RAG: {rag_report.overall_verdict}"
        if rag_report is not None
        else "RAG: OFF"
    )
    banner_html = (
        f'<div class="unified-verdict-banner {variant_cls}">'
        '<div>'
        '<div class="unified-kicker">FINAL CREDIBILITY VERDICT</div>'
        f'<div class="unified-title">{icon} {html.escape(verdict_title)}</div>'
        f'<div class="unified-subtitle">{html.escape(subtitle)}</div>'
        '</div>'
        f'<span class="unified-badge-pill">{html.escape(rag_pill)}</span>'
        '</div>'
    )
    st.markdown(banner_html, unsafe_allow_html=True)


def _record_history(
    mode: str,
    source_label: str,
    word_count: int,
    result: PredictionResult,
    model_name: str,
    rag_report: Optional[FactCheckReport] = None,
) -> None:
    """Append an audited article or URL entry (unified + stylistic + RAG) to session history."""
    final_verdict, _, _, _ = _compute_unified_verdict(result, rag_report)
    stylistic_label = (
        "Standard Journalistic Style"
        if result.label == LABEL_REAL
        else "Atypical / Sensational Style"
    )
    rag_verdict = rag_report.overall_verdict if rag_report is not None else "Disabled"
    rag_conf = (
        f"{rag_report.factual_confidence * 100:.1f}%"
        if rag_report is not None and rag_report.mode == "FULL_RAG"
        else ("Fallback" if rag_report is not None else "—")
    )
    entry = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Mode": mode,
        "Source / Headline": source_label,
        "Final Verdict": final_verdict,
        "Writing Style": stylistic_label,
        "Style Conf": f"{result.confidence * 100:.1f}%",
        "RAG Verdict": rag_verdict,
        "RAG Conf": rag_conf,
        "Words": word_count,
        "Model": _short_model_label(model_name),
    }
    history: List[Dict[str, Any]] = st.session_state["analysis_history"]
    history.insert(0, entry)
    st.session_state["analysis_history"] = history[:50]


def _render_top_navbar(metrics: Optional[Dict[str, Any]]) -> None:
    """Render sleek horizontal top navigation bar with brand, tabs, and live model status."""
    with st.container(key="top_navbar"):
        col_left, col_center, col_right = st.columns([1.15, 2.75, 1.35], vertical_alignment="center")

        with col_left:
            st.markdown(
                '<div class="brand-wrap">'
                '<div class="brand-shield">🛡️</div>'
                '<div>'
                '<div class="brand-title">VeritasAI</div>'
                '<span class="brand-tag">v3.0 · HYBRID RAG</span>'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        with col_center:
            with st.container(key="nav_segmented"):
                nav_cols = st.columns(len(NAV_ITEMS), gap="small")
                active_tab = st.session_state["active_tab"]
                for col, item in zip(nav_cols, NAV_ITEMS):
                    btn_type = "primary" if active_tab == item else "secondary"
                    col.button(
                        item,
                        key=f"nav_btn_{item}",
                        type=btn_type,
                        width="stretch",
                        on_click=_set_tab,
                        args=(item,),
                    )

        with col_right:
            if metrics:
                model_label = _short_model_label(metrics.get("best_model_name", "Model"))
                acc_pct = float(metrics.get("accuracy", 0.0)) * 100.0
                dot_html = '<span class="status-dot"></span>'
                pill_clean = html.escape(f"{model_label} · {acc_pct:.1f}% Acc")
                status_html = (
                    f'<div class="nav-status-wrap">'
                    f'<span class="nav-status-pill">{dot_html}<span>{pill_clean}</span></span>'
                    f'</div>'
                )
            else:
                status_html = (
                    '<div class="nav-status-wrap">'
                    '<span class="nav-status-pill"><span>Model Not Trained</span></span>'
                    '</div>'
                )
            st.markdown(status_html, unsafe_allow_html=True)


def _build_impact_chart_html(result: Optional[PredictionResult]) -> str:
    """Build compact HTML/CSS diverging bar chart of top REAL vs FAKE linguistic drivers."""
    header = (
        '<div class="impact-chart-header">'
        '<span class="impact-chart-title">TOP LINGUISTIC DRIVERS (TF-IDF × WEIGHT)</span>'
        '<span class="impact-chart-legend">'
        '<span class="legend-fake">← FAKE</span>'
        '<span class="legend-real">REAL →</span>'
        '</span>'
        '</div>'
    )

    if result is None:
        return (
            '<div class="impact-chart-box">'
            f'{header}'
            '<div class="impact-empty-note">'
            'Top positive (REAL) and negative (FAKE) token weights will appear here once audited.'
            '</div>'
            '</div>'
        )

    drivers = result.top_features[:6]
    if len(drivers) < 2:
        return (
            '<div class="impact-chart-box">'
            f'{header}'
            '<div class="impact-empty-note">'
            'Low vocabulary overlap — verdict based on limited signals.'
            '</div>'
            '</div>'
        )

    max_mag = max((d.magnitude for d in drivers), default=1.0) or 1.0
    rows_html: List[str] = []
    for feat in drivers:
        pct = min(100.0, max(10.0, (feat.magnitude / max_mag) * 100.0))
        is_real = feat.direction == LABEL_REAL
        safe_term = html.escape(feat.term)
        sign = "+" if is_real else "-"
        arrow = "REAL" if is_real else "FAKE"
        tooltip = html.escape(
            f"{feat.term}: pushes {sign}{feat.magnitude:.3f} toward {arrow} (TF-IDF {feat.tfidf_score:.3f})"
        )
        if is_real:
            left_bar = ""
            right_bar = f'<div class="impact-bar-real" style="width:{pct:.1f}%;"></div>'
            val_cls = "impact-val-real"
        else:
            left_bar = f'<div class="impact-bar-fake" style="width:{pct:.1f}%;"></div>'
            right_bar = ""
            val_cls = "impact-val-fake"

        rows_html.append(
            f'<div class="impact-row" data-tooltip="{tooltip}">'
            f'<span class="impact-term" title="{safe_term}">{safe_term}</span>'
            f'<div class="impact-axis-track">'
            f'<div class="impact-half-left">{left_bar}</div>'
            f'<div class="impact-half-right">{right_bar}</div>'
            f'</div>'
            f'<span class="impact-val {val_cls}">{sign}{feat.magnitude:.3f}</span>'
            f'</div>'
        )

    return (
        '<div class="impact-chart-box">'
        f'{header}'
        f'<div class="impact-rows">{"".join(rows_html)}</div>'
        '</div>'
    )


def _render_verdict_card(
    result: Optional[PredictionResult],
    word_count: int,
    model_name: str,
    mode_label: str,
) -> None:
    """Render Right Bento Column: Royal Cobalt-Blue `03 // WRITING STYLE & TONE AUDIT` card."""
    with st.container(key="verdict_card"):
        header_html = (
            '<div>'
            '<div class="kicker-label kicker-cream">03 // WRITING STYLE &amp; TONE AUDIT</div>'
            '<h2 class="editorial-heading heading-cream">writing style.</h2>'
            '</div>'
        )

        if result is None:
            impact_html = _build_impact_chart_html(None)
            inner_html = (
                '<div class="cream-inner-card">'
                '<div>'
                '<div class="verdict-pill" style="background:#EFEAE0; color:#5A5E6B; border:1px solid #DDD6C7;">'
                '◌ AWAITING AUDIT'
                '</div>'
                '<div class="verdict-progress-track" style="margin-bottom:0;"><div style="width:0%; height:100%;"></div></div>'
                '</div>'
                f'{impact_html}'
                '<div class="mini-stats-grid">'
                '<div class="mini-stat-box" data-tooltip="Run an audit to view calibrated journalistic vs. sensational style scores."><div class="mini-stat-label">Style Confidence</div><div class="mini-stat-value">—</div></div>'
                '<div class="mini-stat-box" data-tooltip="Total whitespace-separated words in the submitted article."><div class="mini-stat-label">Word Count</div><div class="mini-stat-value">0</div></div>'
                f'<div class="mini-stat-box" data-tooltip="Active classifier selected automatically by holdout F1-score."><div class="mini-stat-label">Style Model</div><div class="mini-stat-value">{html.escape(_short_model_label(model_name))}</div></div>'
                '</div>'
                '<div class="leakage-footer-wrap">'
                '<div class="leakage-guard-box">'
                '<strong>Data Leakage Guard Active:</strong> Wire-service datelines '
                '(e.g., <code>WASHINGTON (Reuters) - </code>) and publisher tags are stripped '
                'automatically before TF-IDF scoring.'
                '</div>'
                '</div>'
                '</div>'
            )
            st.markdown(f'<div class="verdict-card-shell">{header_html}{inner_html}</div>', unsafe_allow_html=True)
            return

        is_real = result.label == LABEL_REAL
        conf_pct = result.confidence * 100.0
        is_short_text = word_count < 60
        display_conf = min(conf_pct, 75.0) if is_short_text else conf_pct
        conf_suffix = "*" if is_short_text else ""
        conf_str = f"{display_conf:.1f}%{conf_suffix}"

        real_pct = result.probabilities.get(LABEL_REAL, 0.0) * 100.0
        fake_pct = result.probabilities.get(LABEL_FAKE, 0.0) * 100.0
        clean_token_count = len(result.cleaned_text.split()) if result.cleaned_text else 0

        pill_cls = "verdict-pill-real" if is_real else "verdict-pill-sensational"
        pill_icon = "✓" if is_real else "⚡"
        verdict_label = (
            "STANDARD JOURNALISTIC STYLE"
            if is_real
            else "ATYPICAL / SENSATIONAL STYLE"
        )
        prog_cls = "verdict-progress-real" if is_real else "verdict-progress-fake"
        short_model = html.escape(_short_model_label(model_name))
        impact_html = _build_impact_chart_html(result)

        short_text_html = ""
        if is_short_text:
            short_text_html = (
                f'<div class="short-text-pill">'
                f'⚠ Short Text ({word_count} words) — Style score has lower reliability on headlines alone'
                '</div>'
            )

        cap_note = (
            " Capped at 75.0%* due to short input (< 60 words)."
            if is_short_text
            else ""
        )
        conf_tooltip = html.escape(
            f"Journalistic Style: {real_pct:.1f}% | Sensational Style: {fake_pct:.1f}%.{cap_note}"
        )
        words_tooltip = html.escape(
            f"{word_count:,} raw words → {clean_token_count:,} analyzable tokens after cleaning."
        )
        model_tooltip = html.escape(
            f"{model_name} selected as winning style classifier via holdout F1-score."
        )

        warning_html = ""
        if result.warning and not is_short_text:
            warning_html = (
                f'<div style="background:#FEF3C7; border:1px solid #F59E0B; '
                f'color:#92400E; border-radius:10px; padding:0.65rem 0.85rem; font-size:0.8rem; font-weight:600;">'
                f'Note: {html.escape(result.warning)}'
                f'</div>'
            )

        inner_html = (
            '<div class="cream-inner-card">'
            '<div>'
            f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">'
            f'<span class="verdict-pill {pill_cls}">{pill_icon} {verdict_label} · {conf_str}</span>'
            f'<span style="font-size:0.76rem; font-weight:700; color:#5A5E6B;">{html.escape(mode_label)}</span>'
            f'</div>'
            f'{short_text_html}'
            f'<div class="verdict-progress-track"><div class="{prog_cls}" style="width:{min(max(display_conf, 4.0), 100.0):.1f}%;"></div></div>'
            f'<div style="display:flex; justify-content:space-between; font-size:0.77rem; font-weight:700; color:#5A5E6B;">'
            f'<span>Journalistic Prob: {real_pct:.1f}%</span>'
            f'<span>Sensational Prob: {fake_pct:.1f}%</span>'
            f'</div>'
            '</div>'
            f'{impact_html}'
            '<div class="mini-stats-grid">'
            f'<div class="mini-stat-box" data-tooltip="{conf_tooltip}"><div class="mini-stat-label">Style Confidence</div><div class="mini-stat-value">{conf_str}</div></div>'
            f'<div class="mini-stat-box" data-tooltip="{words_tooltip}"><div class="mini-stat-label">Word Count</div><div class="mini-stat-value">{word_count:,}</div></div>'
            f'<div class="mini-stat-box" data-tooltip="{model_tooltip}"><div class="mini-stat-label">Style Model</div><div class="mini-stat-value">{short_model}</div></div>'
            '</div>'
            '<div class="leakage-footer-wrap">'
            f'{warning_html}'
            '<div class="leakage-guard-box">'
            '<strong>Data Leakage Guard:</strong> Publisher datelines (e.g., '
            '<code>WASHINGTON (Reuters) - </code>) and outlet tags (<code>Reuters</code>, '
            '<code>AP</code>, <code>CNN</code>, <code>Fox News</code>) are automatically '
            'stripped prior to style classification.'
            '</div>'
            '</div>'
            '</div>'
        )
        st.markdown(f'<div class="verdict-card-shell">{header_html}{inner_html}</div>', unsafe_allow_html=True)


def _build_token_pills_html(result: PredictionResult) -> str:
    """Build color-coded inline pills with hover tooltips for top REAL and FAKE words."""
    combined: List[FeatureContribution] = []
    seen_terms = set()
    for feat in result.top_features:
        if feat.term not in seen_terms:
            seen_terms.add(feat.term)
            combined.append(feat)
        if len(combined) >= 10:
            break

    if not combined:
        return (
            '<div style="font-size:0.84rem; color:#5A5E6B;">'
            'No matched vocabulary n-grams found in the submitted text.'
            '</div>'
        )

    pills: List[str] = []
    for feat in combined:
        is_real = feat.direction == LABEL_REAL
        cls = "token-pill-real" if is_real else "token-pill-fake"
        sign = "+" if is_real else "-"
        arrow = "REAL" if is_real else "FAKE"
        safe_term = html.escape(feat.term)
        tooltip = html.escape(
            f"Pushes {sign}{feat.magnitude:.3f} toward {arrow} · TF-IDF {feat.tfidf_score:.3f} · Weight {feat.coefficient:+.3f}"
        )
        pills.append(
            f'<span class="token-pill {cls}" data-tooltip="{tooltip}">'
            f'<span>{safe_term}</span>'
            f'<span class="token-weight">{sign}{feat.magnitude:.3f} {arrow}</span>'
            f'</span>'
        )
    return f'<div class="token-pills-wrap">{"".join(pills)}</div>'


def _render_extracted_card(
    result: Optional[PredictionResult],
    headline: str,
    body_preview: str,
    source_meta: str,
    is_url_mode: bool,
    total_word_count: int = 0,
) -> None:
    """Render Left Bento Column: Warm Cream `extracted content.` / `analyzed text & signals.` card."""
    heading_text = "extracted content." if is_url_mode else "analyzed text & signals."
    kicker_text = "02 // SCRAPED ARTICLE & ATTRIBUTION" if is_url_mode else "02 // ARTICLE PREVIEW & ATTRIBUTION"

    with st.container(key="extracted_card"):
        st.markdown(
            f'<div class="kicker-label kicker-dark">{kicker_text}</div>'
            f'<h2 class="editorial-heading heading-cobalt-md">{heading_text}</h2>',
            unsafe_allow_html=True,
        )

        if result is None:
            empty_msg = (
                "Enter a public news URL in the yellow panel above and click "
                "<strong>Fetch &amp; Audit →</strong> to extract its headline, body paragraphs, "
                "and top contributing words."
                if is_url_mode
                else "Paste an article or load a sample in the yellow panel above and click "
                "<strong>Analyze Article →</strong> to inspect the text preview and top contributing words."
            )
            st.markdown(
                f'<div class="empty-state-box" style="margin-top:1.25rem;">{empty_msg}</div>',
                unsafe_allow_html=True,
            )
            return

        safe_headline = html.escape(headline or "Untitled Article")
        trimmed_body = body_preview[:2500] + ("..." if len(body_preview) > 2500 else "")
        safe_body = html.escape(trimmed_body or "(No body paragraphs extracted)")
        safe_meta = html.escape(source_meta)
        word_count = total_word_count or len((body_preview or "").split())
        pills_html = _build_token_pills_html(result)

        content_html = (
            '<div>'
            '<div class="article-meta-bar">'
            f'<span class="meta-chip">{safe_meta}</span>'
            f'<span class="meta-chip">{word_count:,} words</span>'
            '</div>'
            f'<div class="article-headline-preview">{safe_headline}</div>'
            f'<div class="article-body-preview">{safe_body}</div>'
            '</div>'
            '<div>'
            '<div class="attribution-section-title">Top Contributing Words &amp; Bigrams (Hover for Impact)</div>'
            f'{pills_html}'
            '</div>'
        )
        st.markdown(content_html, unsafe_allow_html=True)

        raw_combined = f"{headline}\n\n{body_preview}".strip() if headline else body_preview
        normalized_ws = " ".join(raw_combined.split())
        stripped_combined = strip_datelines_and_publishers(raw_combined)
        had_leakage = stripped_combined != normalized_ws
        expander_title = (
            "Leakage Guard & Normalized Tokens · Stripped Wire Dateline"
            if had_leakage
            else "Leakage Guard & Normalized Tokens · Clean (No Dateline Tags Found)"
        )

        with st.expander(expander_title, expanded=False):
            st.code(result.cleaned_text or "(empty after cleaning)", language="text")


def _render_api_key_settings(key_suffix: str) -> None:
    """Render collapsible multi-provider API Key Settings inside the hero footer."""
    selected_provider = st.session_state.get("selected_llm_provider", DEFAULT_LLM_PROVIDER)
    if selected_provider not in LLM_PROVIDERS:
        selected_provider = DEFAULT_LLM_PROVIDER

    user_keys: Dict[str, str] = st.session_state.setdefault("user_api_keys", {})
    input_key = f"api_key_input_{selected_provider}_{key_suffix}"
    if input_key in st.session_state:
        user_keys[selected_provider] = str(st.session_state[input_key] or "")

    active_key = get_llm_api_key(selected_provider)
    is_active = bool(active_key)
    status_badge = "ACTIVE" if is_active else "NOT SET"

    with st.expander(f"API Key Settings · {selected_provider}: {status_badge}", expanded=False):
        provider_col, key_col = st.columns([1.0, 1.35], gap="medium")
        with provider_col:
            chosen_provider = st.selectbox(
                "Fact-Checking LLM Provider",
                options=list(LLM_PROVIDERS.keys()),
                key="selected_llm_provider",
            )
        provider_meta = LLM_PROVIDERS[chosen_provider]
        model_name = provider_meta["model"]

        with key_col:
            chosen_input_key = f"api_key_input_{chosen_provider}_{key_suffix}"
            entered_key = st.text_input(
                f"{chosen_provider} API Key",
                value=user_keys.get(chosen_provider, ""),
                key=chosen_input_key,
                type="password",
                placeholder="Paste your API key here and press Enter...",
                help="Stored only in your active Streamlit session memory.",
            )
            user_keys[chosen_provider] = entered_key

        if is_active:
            st.caption("✓ Key active — full AI + live web fact-checking is ready.")
        else:
            st.caption(
                "Paste your API key above and press Enter to activate AI fact-checking. "
                "Without a key, VeritasAI still retrieves live web sources in Search-Only mode."
            )
        st.caption(
            f"Active model: `{model_name}` · What is RAG? Instead of relying on memory, "
            "the AI searches live web news first and cross-checks every claim against real sources."
        )


def _render_rag_toggle_and_help(toggle_key: str) -> bool:
    """Render compact RAG control bar directly below action buttons."""
    st.markdown('<div class="rag-control-bar"></div>', unsafe_allow_html=True)
    t_col, note_col = st.columns([1.05, 1.35], vertical_alignment="center")
    with t_col:
        enable_rag = st.toggle(
            "Enable Live Web Fact-Check (RAG)",
            key=toggle_key,
            help=(
                "RAG (Retrieval-Augmented Generation) searches live news sources on the web "
                "before the AI evaluates the article—so verdicts are grounded in real reporting "
                "rather than AI memory alone."
            ),
        )
    with note_col:
        if enable_rag:
            st.markdown(
                '<span class="rag-timing-pill">'
                '⏳ Deep web search &amp; AI verification can take several minutes depending on network and API speed — please keep this tab open while auditing.'
                '</span>',
                unsafe_allow_html=True,
            )
    st.markdown(
        '<div class="rag-helper-caption">'
        '<strong>What is RAG?</strong> Instead of relying on memory, the AI searches live web news '
        'first and cross-checks every claim against real sources.'
        '</div>',
        unsafe_allow_html=True,
    )
    return enable_rag


def _render_loading_banner(placeholder: Any, stage_label: str, progress_pct: int) -> None:
    """Update the custom animated radar/shimmer progress banner."""
    safe_stage = html.escape(stage_label)
    placeholder.markdown(
        '<div class="rag-loading-banner">'
        '<div class="rag-loading-top">'
        '<div class="rag-loading-title-wrap">'
        '<span class="rag-radar-dot"></span>'
        '<span class="rag-loading-title">VeritasAI Dual-Engine Audit</span>'
        '</div>'
        f'<span class="rag-loading-stage">{safe_stage}</span>'
        '</div>'
        '<div class="rag-shimmer-track">'
        f'<div class="rag-shimmer-bar" style="width:{progress_pct}%;"></div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def _execute_hybrid_audit(
    article_text: str,
    headline: str,
    enable_rag: bool,
) -> tuple[PredictionResult, Optional[FactCheckReport]]:
    """Run 3-stage stylistic + Live Web RAG audit with animated banner and live status."""
    selected_provider = st.session_state.get("selected_llm_provider", DEFAULT_LLM_PROVIDER)
    if selected_provider not in LLM_PROVIDERS:
        selected_provider = DEFAULT_LLM_PROVIDER
    active_key = get_llm_api_key(selected_provider)

    banner_placeholder = st.empty()
    status_container = st.empty()
    rag_report: Optional[FactCheckReport] = None

    with status_container.status("Running Hybrid Credibility & Live Web Audit...", expanded=True):
        stage_1 = "1/3 · Running instant TF-IDF stylistic audit..."
        _render_loading_banner(banner_placeholder, stage_1, 33)
        st.write(stage_1)
        result = predict_article(article_text, model_path=MODEL_PATH, top_k=6)

        if enable_rag:
            stage_2 = "2/3 · Searching live news sources across the web..."
            _render_loading_banner(banner_placeholder, stage_2, 66)
            st.write(stage_2)
            sources = search_live_evidence(
                article_text=article_text,
                headline=headline,
                api_key=active_key,
                provider=selected_provider,
            )

            stage_3 = f"3/3 · Cross-checking claims with {selected_provider} — please wait a moment..."
            _render_loading_banner(banner_placeholder, stage_3, 94)
            st.write(stage_3)
            rag_report = verify_claims_with_rag(
                article_text=article_text,
                sources=sources,
                headline=headline,
                provider=selected_provider,
                api_key=active_key,
            )

    status_container.empty()
    banner_placeholder.empty()
    return result, rag_report


def _render_rag_fact_check_card(
    stylistic_result: Optional[PredictionResult],
    rag_report: Optional[FactCheckReport],
) -> None:
    """Render full-width 04 // LIVE WEB RAG FACT-CHECK bento card below the 2-column row."""
    if stylistic_result is None or rag_report is None:
        return

    verdict_cls_map = {
        "VERIFIED": "rag-pill-verified",
        "FALSE": "rag-pill-false",
        "MISLEADING": "rag-pill-misleading",
        "UNVERIFIED": "rag-pill-unverified",
    }
    verdict_icon_map = {
        "VERIFIED": "✓",
        "FALSE": "✕",
        "MISLEADING": "⚠",
        "UNVERIFIED": "◌",
    }
    pill_cls = verdict_cls_map.get(rag_report.overall_verdict, "rag-pill-unverified")
    pill_icon = verdict_icon_map.get(rag_report.overall_verdict, "◌")
    conf_display = (
        f"{rag_report.factual_confidence * 100:.1f}%"
        if rag_report.mode == "FULL_RAG"
        else "N/A (Search-Only)"
    )
    mode_label = "FULL RAG · AI + WEB" if rag_report.mode == "FULL_RAG" else "SEARCH-ONLY FALLBACK"

    mismatch_html = ""
    if (
        stylistic_result.label == LABEL_REAL
        and stylistic_result.confidence >= 0.60
        and rag_report.overall_verdict in {"FALSE", "MISLEADING"}
    ):
        mismatch_html = (
            '<div class="mismatch-banner">'
            '<strong>⚠ Stylistic vs. Factual Mismatch:</strong> This text uses formal, neutral '
            'language typical of real news, but live web sources contradict its factual claims.'
            '</div>'
        )

    claims_html = ""
    if rag_report.claims:
        claim_cards: List[str] = []
        for claim_item in rag_report.claims:
            c_cls = verdict_cls_map.get(claim_item.status, "rag-pill-unverified")
            c_icon = verdict_icon_map.get(claim_item.status, "◌")
            src_links: List[str] = []
            for s_url in claim_item.source_urls:
                if not is_valid_http_url(s_url):
                    continue
                safe_href = html.escape(s_url.strip())
                domain_lbl = html.escape(_extract_domain(s_url))
                src_links.append(
                    f'<a class="claim-source-link" href="{safe_href}" target="_blank" rel="noopener noreferrer">'
                    f'{domain_lbl} ↗</a>'
                )
            if src_links:
                links_row = f'<div class="claim-sources-row">{"".join(src_links)}</div>'
            else:
                links_row = (
                    '<div class="claim-sources-row">'
                    '<span class="claim-no-source-badge">No matching source found</span>'
                    '</div>'
                )
            claim_cards.append(
                '<div class="claim-card">'
                f'<div><span class="rag-verdict-pill {c_cls}" style="font-size:0.72rem; padding:0.28rem 0.68rem;">{c_icon} {html.escape(claim_item.status)}</span></div>'
                f'<div class="claim-text">{html.escape(claim_item.claim)}</div>'
                f'<div class="claim-explanation">{html.escape(claim_item.explanation)}</div>'
                f'{links_row}'
                '</div>'
            )
        claims_html = (
            '<div class="rag-section-label">Claim-by-Claim Verification</div>'
            f'<div class="claims-grid">{"".join(claim_cards)}</div>'
        )

    sources_html = ""
    valid_sources = [src for src in rag_report.sources if is_valid_http_url(src.url)]
    if valid_sources:
        src_cards: List[str] = []
        for src in valid_sources:
            safe_href = html.escape(src.url.strip())
            src_cards.append(
                f'<a class="source-card" href="{safe_href}" target="_blank" rel="noopener noreferrer">'
                f'<span class="source-domain">{html.escape(src.domain)} ↗</span>'
                f'<span class="source-title">{html.escape(src.title)}</span>'
                f'<span class="source-snippet">{html.escape(src.snippet or "No preview snippet returned.")}</span>'
                '</a>'
            )
        sources_html = (
            '<div class="rag-section-label">Retrieved Live Web Sources</div>'
            f'<div class="sources-grid">{"".join(src_cards)}</div>'
        )
    else:
        sources_html = (
            '<div class="rag-section-label">Retrieved Live Web Sources</div>'
            '<div class="impact-empty-note">No external web snippets were returned for this query.</div>'
        )

    with st.container(key="rag_fact_check_card"):
        full_html = (
            '<div class="rag-header-row">'
            '<div>'
            '<div class="kicker-label kicker-dark">04 // LIVE WEB RAG FACT-CHECK</div>'
            '<h2 class="editorial-heading heading-cobalt-md">factual verification.</h2>'
            '</div>'
            '<div class="rag-meta-pills">'
            f'<span class="rag-verdict-pill {pill_cls}">{pill_icon} {html.escape(rag_report.overall_verdict)}</span>'
            f'<span class="rag-stat-chip">Factual Confidence: {html.escape(conf_display)}</span>'
            f'<span class="rag-stat-chip">Sources Checked: {len(rag_report.sources)}</span>'
            f'<span class="rag-stat-chip">{mode_label}</span>'
            '</div>'
            '</div>'
            f'{mismatch_html}'
            f'<div class="rag-summary-box">{html.escape(rag_report.summary)}</div>'
            f'{claims_html}'
            f'{sources_html}'
        )
        st.markdown(full_html, unsafe_allow_html=True)


def _render_analyzer_view(best_model_name: str) -> None:
    """Render Analyzer (Paste Text) bento layout."""
    with st.container(key="hero_card"):
        col_left, col_right = st.columns([1.05, 1.35], gap="large")

        with col_left:
            st.markdown(
                '<div class="kicker-label kicker-dark">VERITASAI // LIVE AUDIT &amp; MISINFORMATION RADAR</div>'
                '<h1 class="editorial-heading heading-cobalt">wait, is it real?</h1>'
                '<p class="hero-subcopy">'
                'Paste any news headline and article body to run a dual-engine audit combining '
                'TF-IDF linguistic analysis (with dateline leakage stripping) and live web RAG fact-checking.'
                '</p>',
                unsafe_allow_html=True,
            )

        with col_right:
            article_input = st.text_area(
                "Article Headline & Body",
                key="article_text",
                height=175,
                placeholder="Paste a news headline and full article text here...",
            )
            b1, b2, b3, b4 = st.columns([1.5, 1.0, 1.0, 0.75], gap="small")
            analyze_clicked = b1.button("Analyze Article →", type="primary", width="stretch")
            b2.button("Real Sample", on_click=_load_real_sample, width="stretch")
            b3.button("Fake Sample", on_click=_load_fake_sample, width="stretch")
            b4.button("Clear", on_click=_clear_text_input, width="stretch")
            enable_rag = _render_rag_toggle_and_help("enable_rag_text")

        if analyze_clicked or st.session_state.get("trigger_text_analysis"):
            st.session_state["trigger_text_analysis"] = False
            if not article_input.strip():
                st.warning("Please paste an article headline or body text before auditing.")
            else:
                headline, _ = _derive_headline_and_body(article_input)
                result, rag_report = _execute_hybrid_audit(
                    article_text=article_input,
                    headline=headline,
                    enable_rag=enable_rag,
                )
                st.session_state["text_result"] = result
                st.session_state["text_rag_report"] = rag_report
                st.session_state["text_raw"] = article_input
                _record_history(
                    mode="Paste Text",
                    source_label=headline[:75] + ("..." if len(headline) > 75 else ""),
                    word_count=len(article_input.split()),
                    result=result,
                    model_name=best_model_name,
                    rag_report=rag_report,
                )

        live_words = len((st.session_state.get("article_text") or "").split())
        st.markdown(
            '<div class="hero-status-strip">'
            '<span class="hero-pill hero-pill-active">Dateline Stripping: ACTIVE</span>'
            f'<span class="hero-pill">Word Count: {live_words:,}</span>'
            f'<span class="hero-pill">Web RAG: {"ENABLED" if enable_rag else "OFF"}</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        _render_api_key_settings("text")

    text_result: Optional[PredictionResult] = st.session_state.get("text_result")
    text_rag_report: Optional[FactCheckReport] = st.session_state.get("text_rag_report")
    text_raw: str = st.session_state.get("text_raw", "")
    headline, body = _derive_headline_and_body(text_raw)

    _render_unified_verdict_banner(text_result, text_rag_report)

    col_content, col_verdict = st.columns(2, gap="large")
    text_word_count = len(text_raw.split())
    with col_content:
        _render_extracted_card(
            result=text_result,
            headline=headline,
            body_preview=body or text_raw,
            source_meta="Pasted Article",
            is_url_mode=False,
            total_word_count=text_word_count,
        )
    with col_verdict:
        _render_verdict_card(
            result=text_result,
            word_count=text_word_count,
            model_name=best_model_name,
            mode_label="Direct Text Audit",
        )

    _render_rag_fact_check_card(text_result, text_rag_report)


def _render_url_scanner_view(best_model_name: str) -> None:
    """Render URL Scanner bento layout."""
    with st.container(key="hero_card"):
        col_left, col_right = st.columns([1.05, 1.35], gap="large")

        with col_left:
            st.markdown(
                '<div class="kicker-label kicker-dark">VERITASAI // LIVE AUDIT &amp; MISINFORMATION RADAR</div>'
                '<h1 class="editorial-heading heading-cobalt">check the source.</h1>'
                '<p class="hero-subcopy">'
                'Paste a live news article URL to extract its headline and body paragraphs, run '
                'dateline-safe linguistic scoring, and cross-verify claims against live web sources.'
                '</p>',
                unsafe_allow_html=True,
            )

        with col_right:
            url_input = st.text_input(
                "News Article URL",
                key="article_url",
                placeholder="https://www.reuters.com/world/...",
            )
            u1, u2 = st.columns([2.2, 0.8], gap="small")
            fetch_clicked = u1.button("Fetch & Audit →", type="primary", width="stretch")
            u2.button("Clear", key="clear_url_btn", on_click=_clear_url_input, width="stretch")
            enable_rag = _render_rag_toggle_and_help("enable_rag_url")

            if fetch_clicked:
                try:
                    with st.spinner("Fetching & extracting article content..."):
                        scraped = scrape_article(url_input)
                    result, rag_report = _execute_hybrid_audit(
                        article_text=scraped.full_text,
                        headline=scraped.title,
                        enable_rag=enable_rag,
                    )
                    st.session_state["url_scraped"] = scraped
                    st.session_state["url_result"] = result
                    st.session_state["url_rag_report"] = rag_report
                    label_txt = scraped.title or scraped.url
                    _record_history(
                        mode="URL Scanner",
                        source_label=label_txt[:75] + ("..." if len(label_txt) > 75 else ""),
                        word_count=len(scraped.full_text.split()),
                        result=result,
                        model_name=best_model_name,
                        rag_report=rag_report,
                    )
                except ArticleScrapeError as exc:
                    st.error(str(exc))

        scraped_obj: Optional[ScrapedArticle] = st.session_state.get("url_scraped")
        url_words = len(scraped_obj.full_text.split()) if scraped_obj else 0
        domain = _extract_domain(scraped_obj.url if scraped_obj else st.session_state.get("article_url", ""))
        st.markdown(
            '<div class="hero-status-strip">'
            '<span class="hero-pill hero-pill-active">Dateline Stripping: ACTIVE</span>'
            f'<span class="hero-pill">Word Count: {url_words:,}</span>'
            f'<span class="hero-pill">Domain: {html.escape(domain)}</span>'
            f'<span class="hero-pill">Web RAG: {"ENABLED" if enable_rag else "OFF"}</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        _render_api_key_settings("url")

    url_result: Optional[PredictionResult] = st.session_state.get("url_result")
    url_rag_report: Optional[FactCheckReport] = st.session_state.get("url_rag_report")

    _render_unified_verdict_banner(url_result, url_rag_report)

    col_content, col_verdict = st.columns(2, gap="large")
    with col_content:
        _render_extracted_card(
            result=url_result,
            headline=scraped_obj.title if scraped_obj else "",
            body_preview=scraped_obj.body if scraped_obj else "",
            source_meta=f"Source: {domain} ({scraped_obj.paragraph_count} paragraphs)" if scraped_obj else "URL",
            is_url_mode=True,
            total_word_count=url_words,
        )
    with col_verdict:
        _render_verdict_card(
            result=url_result,
            word_count=url_words,
            model_name=best_model_name,
            mode_label=f"URL · {domain}",
        )

    _render_rag_fact_check_card(url_result, url_rag_report)


def _plot_confusion_matrix(cm_matrix: List[List[int]], labels: List[str], model_name: str) -> plt.Figure:
    """Render a confusion matrix figure styled for the warm cream surface."""
    arr = np.asarray(cm_matrix, dtype=int)
    fig, ax = plt.subplots(figsize=(4.8, 3.9), dpi=140)
    fig.patch.set_facecolor("#FCF9F2")
    ax.set_facecolor("#FCF9F2")

    im = ax.imshow(arr, cmap="Blues", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#141518", labelsize=8)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([f"Pred {lbl}" for lbl in labels], fontsize=9, fontweight="bold", color="#141518")
    ax.set_yticklabels([f"Actual {lbl}" for lbl in labels], fontsize=9, fontweight="bold", color="#141518")
    ax.set_title(
        f"Confusion Matrix · {_short_model_label(model_name)}",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
        color="#141518",
    )

    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = int(arr[i, j])
            ax.text(
                j,
                i,
                f"{val}",
                ha="center",
                va="center",
                fontsize=13,
                fontweight="bold",
                color="white" if val > thresh else "#141518",
            )

    for spine in ax.spines.values():
        spine.set_edgecolor("#D6D0C2")

    fig.tight_layout()
    return fig


def _plot_model_comparison(models_data: Dict[str, Dict[str, Any]]) -> plt.Figure:
    """Render Accuracy vs F1 comparison chart harmonized with cream/cobalt/charcoal palette."""
    names = [_short_model_label(n) for n in models_data.keys()]
    f1_scores = [m.get("f1_score", 0.0) * 100.0 for m in models_data.values()]
    acc_scores = [m.get("accuracy", 0.0) * 100.0 for m in models_data.values()]

    y = np.arange(len(names))
    height = 0.34

    fig, ax = plt.subplots(figsize=(5.5, 3.2), dpi=140)
    fig.patch.set_facecolor("#FCF9F2")
    ax.set_facecolor("#FCF9F2")

    ax.barh(y - height / 2, acc_scores, height, label="Accuracy (%)", color="#141518")
    ax.barh(y + height / 2, f1_scores, height, label="F1 Score (%)", color="#1644D8")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9, fontweight="bold", color="#141518")
    ax.set_xlim(0, 110)
    ax.set_xlabel("Score (%)", fontsize=9, color="#5A5E6B")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#9CA3AF")
    ax.legend(loc="lower right", frameon=True, facecolor="#FCF9F2", edgecolor="#D6D0C2", fontsize=8.5)
    ax.invert_yaxis()

    for idx, (acc_v, f1_v) in enumerate(zip(acc_scores, f1_scores)):
        ax.text(min(acc_v + 1.0, 103), idx - height / 2, f"{acc_v:.1f}%", va="center", fontsize=8, color="#141518")
        ax.text(min(f1_v + 1.0, 103), idx + height / 2, f"{f1_v:.1f}%", va="center", fontsize=8, fontweight="bold", color="#1644D8")

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_edgecolor("#D6D0C2")

    fig.tight_layout()
    return fig


def _render_benchmarks_view(metrics: Optional[Dict[str, Any]]) -> None:
    """Render Benchmarks tab with editorial bento KPI cards, comparison table, and confusion matrix."""
    if metrics is None or "models" not in metrics:
        with st.container(key="hero_card"):
            st.markdown(
                '<div class="kicker-label kicker-dark">MODEL BENCHMARKS</div>'
                '<h1 class="editorial-heading heading-cobalt">no benchmark data yet.</h1>'
                '<p class="hero-subcopy">Run <code>python -m src.train --demo</code> to train and benchmark all three classifiers.</p>',
                unsafe_allow_html=True,
            )
        return

    best_name = metrics.get("best_model_name", "LogisticRegression")
    best_short = html.escape(_short_model_label(best_name))
    f1_pct = float(metrics.get("f1_score", 0.0)) * 100.0
    acc_pct = float(metrics.get("accuracy", 0.0)) * 100.0
    vocab_size = int(metrics.get("vocabulary_size", 0))
    leakage_ok = bool(metrics.get("leakage_prevention", False))
    dataset_lbl = "Synthetic Demo" if metrics.get("dataset_source") == "synthetic_demo" else "Kaggle True/Fake"

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        st.markdown(
            f'<div class="kpi-card kpi-yellow">'
            f'<div class="kpi-label">Winning Classifier</div>'
            f'<div class="kpi-value" style="font-size:1.75rem;">{best_short}</div>'
            f'<div class="kpi-sub">Selected via Holdout F1 · {dataset_lbl}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card kpi-cobalt">'
            f'<div class="kpi-label">Holdout F1 / Accuracy</div>'
            f'<div class="kpi-value">{f1_pct:.1f}%</div>'
            f'<div class="kpi-sub">Accuracy: {acc_pct:.1f}% · ROC-AUC: {metrics.get("roc_auc", 0.0):.4f}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card kpi-cream">'
            f'<div class="kpi-label">TF-IDF Vocabulary</div>'
            f'<div class="kpi-value">{vocab_size:,}</div>'
            f'<div class="kpi-sub">N-grams {tuple(metrics.get("ngram_range", [1, 2]))} · {metrics.get("total_samples", 0)} docs</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with k4:
        guard_val = "Active" if leakage_ok else "Off"
        st.markdown(
            f'<div class="kpi-card kpi-dark">'
            f'<div class="kpi-label">Leakage Prevention</div>'
            f'<div class="kpi-value" style="color:#F9D65C;">{guard_val}</div>'
            f'<div class="kpi-sub">Strips Reuters, AP, CNN, Fox News datelines</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height:1.1rem;"></div>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1.0, 1.35], gap="large")
    with col_left:
        with st.container(key="bench_left_card"):
            st.markdown(
                '<div class="kicker-label kicker-cream">WINNING MODEL DIAGNOSTICS</div>'
                '<h2 class="editorial-heading heading-cream">confusion matrix.</h2>',
                unsafe_allow_html=True,
            )
            cm_data = metrics.get("confusion_matrix", {})
            if cm_data and "matrix" in cm_data and "labels" in cm_data:
                st.markdown('<div class="cream-inner-card" style="padding:0.85rem;">', unsafe_allow_html=True)
                cm_fig = _plot_confusion_matrix(cm_data["matrix"], cm_data["labels"], best_name)
                st.pyplot(cm_fig, width="stretch")
                plt.close(cm_fig)
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown(
                '<div class="cream-inner-card" style="margin-top:0.9rem;">'
                '<div class="leakage-guard-box">'
                '<strong>Why Data-Leakage Hygiene Matters:</strong> Kaggle real articles almost always '
                'begin with <code>WASHINGTON (Reuters) -</code>. Stripping wire datelines and outlet tags '
                'forces all 3 benchmarked classifiers to generalize from tone, phrasing, and structure.'
                '</div>'
                '</div>',
                unsafe_allow_html=True,
            )

    with col_right:
        with st.container(key="bench_right_card"):
            st.markdown(
                '<div class="kicker-label kicker-dark">3-CLASSIFIER EVALUATION SUITE</div>'
                '<h2 class="editorial-heading heading-cobalt-md">model benchmarks.</h2>',
                unsafe_allow_html=True,
            )

            models_data: Dict[str, Dict[str, Any]] = metrics["models"]
            rows = []
            for name, m in models_data.items():
                rows.append(
                    {
                        "Classifier": f"★ {_short_model_label(name)}" if m.get("is_best") else _short_model_label(name),
                        "Status": "Winner" if m.get("is_best") else "Evaluated",
                        "Accuracy": f"{m.get('accuracy', 0.0) * 100:.2f}%",
                        "Precision": f"{m.get('precision', 0.0) * 100:.2f}%",
                        "Recall": f"{m.get('recall', 0.0) * 100:.2f}%",
                        "F1 Score": f"{m.get('f1_score', 0.0) * 100:.2f}%",
                        "CV Acc": f"{m.get('cv_accuracy_mean', 0.0) * 100:.2f}%",
                    }
                )
            st.markdown('<div style="margin-top:0.9rem;"></div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

            comp_fig = _plot_model_comparison(models_data)
            st.pyplot(comp_fig, width="stretch")
            plt.close(comp_fig)


def _render_history_view() -> None:
    """Render History tab with butter-yellow summary header and warm cream audit ledger."""
    history: List[Dict[str, Any]] = st.session_state.get("analysis_history", [])
    total_count = len(history)
    real_count = sum(1 for row in history if row.get("Final Verdict") == "VERIFIED FACTUAL NEWS")
    fake_count = sum(1 for row in history if row.get("Final Verdict") == "FALSE / DEBUNKED CLAIM")

    with st.container(key="hero_card"):
        col_left, col_right = st.columns([1.4, 1.0], gap="large")
        with col_left:
            st.markdown(
                '<div class="kicker-label kicker-dark">SESSION AUDIT LOG</div>'
                '<h1 class="editorial-heading heading-cobalt">audit history.</h1>'
                '<p class="hero-subcopy">'
                'Review every pasted article and scraped URL audited during this session, '
                'or export the full audit log to CSV.'
                '</p>',
                unsafe_allow_html=True,
            )
        with col_right:
            st.markdown(
                '<div class="mini-stats-grid" style="margin-top:0.65rem;">'
                f'<div class="mini-stat-box" style="background:#FCF9F2;"><div class="mini-stat-label">Total Audits</div><div class="mini-stat-value">{total_count}</div></div>'
                f'<div class="mini-stat-box" style="background:#FCF9F2;"><div class="mini-stat-label">Verified</div><div class="mini-stat-value" style="color:#16A34A;">{real_count}</div></div>'
                f'<div class="mini-stat-box" style="background:#FCF9F2;"><div class="mini-stat-label">Debunked</div><div class="mini-stat-value" style="color:#E5484D;">{fake_count}</div></div>'
                '</div>',
                unsafe_allow_html=True,
            )

    with st.container(key="history_table_card"):
        head_col, btn_export_col, btn_clear_col = st.columns([2.6, 0.9, 0.9], vertical_alignment="center")
        with head_col:
            st.markdown(
                '<div class="kicker-label kicker-dark">RECENT VERDICTS</div>'
                '<h2 class="editorial-heading heading-cobalt-md">session ledger.</h2>',
                unsafe_allow_html=True,
            )

        if history:
            history_df = pd.DataFrame(history)
            csv_bytes = history_df.to_csv(index=False).encode("utf-8")
            with btn_export_col:
                st.download_button(
                    label="Export CSV ↓",
                    data=csv_bytes,
                    file_name="veritas_audit_history.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with btn_clear_col:
                st.button("Clear History", on_click=_clear_history, width="stretch")

            st.markdown('<div style="margin-top:0.85rem;"></div>', unsafe_allow_html=True)
            st.dataframe(history_df, width="stretch", hide_index=True)
        else:
            st.markdown(
                '<div class="empty-state-box">'
                'No articles audited yet in this session. Head to <strong>Analyzer</strong> or '
                '<strong>URL Scanner</strong> to run your first audit.'
                '</div>',
                unsafe_allow_html=True,
            )


def _render_missing_model_banner() -> None:
    """Display graceful instructions when models/best_model.joblib is absent."""
    with st.container(key="hero_card"):
        st.markdown(
            '<div class="kicker-label kicker-dark">SETUP REQUIRED</div>'
            '<h1 class="editorial-heading heading-cobalt">train the model first.</h1>'
            '<p class="hero-subcopy">'
            'No serialized pipeline was found at <code>models/best_model.joblib</code>. '
            'Run the command below to benchmark all three classifiers and generate model artifacts:'
            '</p>',
            unsafe_allow_html=True,
        )
        st.code("python -m src.train --demo", language="bash")


def main() -> None:
    """Main Streamlit dashboard entrypoint."""
    _inject_styles()
    _init_session_state()

    metrics = load_metrics(METRICS_PATH)
    _render_top_navbar(metrics)

    if not MODEL_PATH.exists():
        _render_missing_model_banner()
        return

    best_model_name = metrics.get("best_model_name", "LogisticRegression") if metrics else "LogisticRegression"
    active_tab = st.session_state["active_tab"]

    if active_tab == "Analyzer":
        _render_analyzer_view(best_model_name)
    elif active_tab == "URL Scanner":
        _render_url_scanner_view(best_model_name)
    elif active_tab == "Benchmarks":
        _render_benchmarks_view(metrics)
    elif active_tab == "History":
        _render_history_view()


if __name__ == "__main__":
    main()
