"""Live URL article extraction for the Fake News Text Classifier."""

from __future__ import annotations

import html as html_lib
import json
import re
from dataclasses import dataclass
from typing import Any, List, Tuple
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from src.config import SCRAPER_TIMEOUT_SECONDS

_WHITESPACE_RE = re.compile(r"\s+")

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_WIKIMEDIA_HEADERS = {
    "User-Agent": "VeritasAI/2.2 (Fake News Classifier; Python requests)",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

_PAYWALL_MARKERS = (
    "subscribe to continue",
    "subscription required",
    "subscribers only",
    "already a subscriber",
    "create a free account to read",
    "you have reached your article limit",
    "to continue reading, please subscribe",
    "sign in to read the full article",
    "please enable javascript and cookies",
)

_NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "nav",
    "footer",
    "header",
    "aside",
    "form",
    "iframe",
    "svg",
)

_MIN_PARAGRAPH_CHARS = 40

_BOILERPLATE_PHRASES = (
    "affiliate links",
    "earn us a commission",
    "learn more",
    "subscribe",
    "subscribe to",
    "newsletter",
    "sign up",
    "get more",
    "cookie policy",
    "privacy policy",
    "community guidelines",
    "be respectful",
    "all rights reserved",
)

_JSONLD_FALLBACK_WORD_THRESHOLD = 80


class ArticleScrapeError(Exception):
    """Raised when an article URL cannot be fetched or contains no usable text."""


@dataclass(frozen=True)
class ScrapedArticle:
    """Extracted article metadata and text from a news URL."""

    url: str
    title: str
    body: str
    full_text: str
    paragraph_count: int


def validate_url(url: str) -> str:
    """Validate and normalize an HTTP/HTTPS article URL."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ArticleScrapeError("Please enter a news article URL.")

    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ArticleScrapeError(
            "Invalid URL. Please provide a full link starting with https:// or http://."
        )
    return cleaned


def _clean_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _extract_title(soup: BeautifulSoup) -> str:
    """Extract the most likely article headline from HTML metadata or headings."""
    for attr_name, attr_val in (("property", "og:title"), ("name", "twitter:title")):
        meta = soup.find("meta", attrs={attr_name: attr_val})
        if meta and meta.get("content"):
            title = _clean_whitespace(str(meta["content"]))
            if title:
                return title

    h1 = soup.find("h1")
    if h1:
        title = _clean_whitespace(h1.get_text(" ", strip=True))
        if title:
            return title

    if soup.title:
        title = _clean_whitespace(soup.title.get_text(" ", strip=True))
        if title:
            return title

    return ""


def _is_article_paragraph(text: str) -> bool:
    """Return True if a cleaned <p> tag looks like real article prose."""
    if len(text) < _MIN_PARAGRAPH_CHARS:
        return False
    lowered = text.lower()
    return not any(phrase in lowered for phrase in _BOILERPLATE_PHRASES)


def _extract_paragraphs(root: BeautifulSoup) -> List[str]:
    """Collect cleaned, non-boilerplate article paragraphs from an HTML subtree."""
    paragraphs: List[str] = []
    for p in root.find_all("p"):
        p_text = _clean_whitespace(p.get_text(" ", strip=True))
        if _is_article_paragraph(p_text):
            paragraphs.append(p_text)
    return paragraphs


def _find_jsonld_fields(node: Any) -> Tuple[str, str]:
    """Recursively search JSON-LD objects/arrays for ``articleBody`` and ``headline``."""
    if isinstance(node, list):
        for item in node:
            hl, body = _find_jsonld_fields(item)
            if body:
                return hl, body
        return "", ""

    if isinstance(node, dict):
        raw_body = node.get("articleBody")
        if isinstance(raw_body, str) and raw_body.strip():
            raw_headline = node.get("headline") or node.get("name") or ""
            headline = _clean_whitespace(html_lib.unescape(str(raw_headline))) if raw_headline else ""
            return headline, html_lib.unescape(raw_body)

        for key in ("@graph", "mainEntity", "itemListElement"):
            if key in node:
                hl, body = _find_jsonld_fields(node[key])
                if body:
                    return hl, body

    return "", ""


def _extract_jsonld_article(soup: BeautifulSoup) -> Tuple[str, List[str]]:
    """Extract headline and cleaned paragraphs from ``<script type="application/ld+json">``."""
    for script in soup.find_all("script", attrs={"type": re.compile(r"application/ld\+json", re.I)}):
        raw_json = script.string or script.get_text()
        if not raw_json or not raw_json.strip():
            continue
        try:
            payload = json.loads(raw_json)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue

        jsonld_headline, raw_body = _find_jsonld_fields(payload)
        if not raw_body:
            continue

        paragraphs: List[str] = []
        for chunk in re.split(r"\r?\n+", raw_body):
            cleaned_chunk = _clean_whitespace(chunk)
            if _is_article_paragraph(cleaned_chunk):
                paragraphs.append(cleaned_chunk)
        if paragraphs:
            return jsonld_headline, paragraphs

    return "", []


def extract_article_from_html(html_content: str, url: str = "") -> ScrapedArticle:
    """Extract headline and main paragraph text from raw HTML content.

    Uses semantic ``<article>`` / ``<main>`` / ``<p>`` extraction first, falling
    back to ``<script type="application/ld+json">`` (``articleBody``) when HTML
    paragraphs yield fewer than 80 words.

    Raises:
        ArticleScrapeError: If the page is empty, unreadable, or paywalled.
    """
    if not html_content or not html_content.strip():
        raise ArticleScrapeError("The fetched page returned empty HTML content.")

    soup = BeautifulSoup(html_content, "html.parser")
    raw_page_text = _clean_whitespace(soup.get_text(" ", strip=True)).lower()
    title = _extract_title(soup)
    jsonld_title, jsonld_paragraphs = _extract_jsonld_article(soup)

    for tag in soup.find_all(_NOISE_TAGS):
        tag.decompose()

    # Prefer semantic article/main containers when they contain paragraphs
    container = soup.find("article") or soup.find("main") or soup
    paragraphs = _extract_paragraphs(container)

    # Fallback to document-wide <p> tags if container yielded nothing
    if not paragraphs and container is not soup:
        paragraphs = _extract_paragraphs(soup)

    html_word_count = len(" ".join(paragraphs).split())
    jsonld_word_count = len(" ".join(jsonld_paragraphs).split())
    if html_word_count < _JSONLD_FALLBACK_WORD_THRESHOLD and jsonld_word_count > html_word_count:
        paragraphs = jsonld_paragraphs
        if not title and jsonld_title:
            title = jsonld_title

    body = "\n\n".join(paragraphs).strip()
    has_paywall_marker = any(marker in raw_page_text for marker in _PAYWALL_MARKERS)

    if len(body) < 40:
        if has_paywall_marker:
            raise ArticleScrapeError(
                "This page appears to be paywalled or requires login; article text could not be extracted."
            )
        raise ArticleScrapeError(
            "Could not extract readable article paragraphs from this URL (page may be empty or JS-rendered)."
        )

    if has_paywall_marker and len(body) < 250:
        raise ArticleScrapeError(
            "Only a short preview was found behind a paywall; please paste the full article text manually."
        )

    full_text = f"{title}\n\n{body}".strip() if title else body
    return ScrapedArticle(
        url=url,
        title=title,
        body=body,
        full_text=full_text,
        paragraph_count=len(paragraphs),
    )


def scrape_article(
    url: str,
    timeout: int = SCRAPER_TIMEOUT_SECONDS,
) -> ScrapedArticle:
    """Fetch a news URL and extract its headline and body text.

    Args:
        url: HTTP/HTTPS article URL.
        timeout: Request timeout in seconds.

    Returns:
        ScrapedArticle containing title, body, combined text, and paragraph count.

    Raises:
        ArticleScrapeError: On invalid URL, timeout, HTTP error, or empty/paywalled content.
    """
    validated_url = validate_url(url)
    host = (urlparse(validated_url).hostname or "").lower()
    headers = (
        _WIKIMEDIA_HEADERS
        if host.endswith(("wikipedia.org", "wikimedia.org"))
        else _DEFAULT_HEADERS
    )

    try:
        response = requests.get(
            validated_url,
            headers=headers,
            timeout=timeout,
            allow_redirects=True,
        )
    except requests.exceptions.Timeout as exc:
        raise ArticleScrapeError(
            f"Request timed out after {timeout} seconds while fetching the URL."
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise ArticleScrapeError(
            "Unable to connect to the website. Check the URL or your internet connection."
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise ArticleScrapeError(f"Failed to fetch URL: {exc}") from exc

    if response.status_code in {401, 402, 403, 451}:
        raise ArticleScrapeError(
            f"Access blocked or paywalled (HTTP {response.status_code}). Try pasting the article text directly."
        )
    if response.status_code >= 400:
        raise ArticleScrapeError(
            f"Failed to load article (HTTP {response.status_code})."
        )

    content_type = response.headers.get("Content-Type", "").lower()
    if content_type and "html" not in content_type and "text" not in content_type:
        raise ArticleScrapeError(
            f"Unsupported content type ({content_type}); please provide a web article URL."
        )

    return extract_article_from_html(response.text, url=response.url or validated_url)
