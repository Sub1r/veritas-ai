"""Live Web-Search RAG Fact-Checker supporting Gemini, OpenAI, Anthropic, and Groq."""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any, Dict, List, Literal, Optional, Set
from urllib.parse import parse_qs, unquote, urlparse

import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.config import (
    DEFAULT_LLM_PROVIDER,
    GEMINI_FALLBACK_MODEL,
    GEMINI_MODEL,
    LLM_PROVIDERS,
    MAX_SEARCH_RESULTS,
    get_llm_api_key,
)
from src.preprocessing import strip_datelines_and_publishers

try:
    from ddgs import DDGS
except ImportError:  # pragma: no cover - legacy fallback
    from duckduckgo_search import DDGS  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CLEAN_QUERY_RE = re.compile(r"[^\w\s'-]")
_WORD_RE = re.compile(r"[a-z0-9]+")
_WS_RE = re.compile(r"\s+")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_YAHOO_RU_RE = re.compile(r"/RU=([^/]+)")

SEARCH_TIMEOUT_SECONDS = 10
LLM_TIMEOUT_SECONDS = 30
LLM_TIMEOUT_MS = LLM_TIMEOUT_SECONDS * 1000

_FILLER_WORDS: Set[str] = set(ENGLISH_STOP_WORDS) | {
    "breaking",
    "exclusive",
    "shocking",
    "urgent",
    "warning",
    "report",
    "reports",
    "reported",
    "says",
    "said",
    "amid",
    "according",
    "today",
    "tonight",
    "yesterday",
    "week",
    "month",
    "year",
    "new",
    "just",
    "claims",
    "claim",
    "wont",
    "dont",
    "believe",
    "read",
    "share",
    "click",
}

VerdictStatus = Literal["VERIFIED", "FALSE", "MISLEADING", "UNVERIFIED"]


class EvidenceSource(BaseModel):
    """Single retrieved web search source used for factual grounding."""

    title: str
    url: str
    domain: str
    snippet: str


class ClaimVerification(BaseModel):
    """Verification outcome for an individual factual claim extracted from the article."""

    claim: str
    status: VerdictStatus
    explanation: str
    source_urls: List[str] = Field(default_factory=list)


class FactCheckReport(BaseModel):
    """Structured RAG fact-checking report for a news article."""

    overall_verdict: VerdictStatus
    factual_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    summary: str
    claims: List[ClaimVerification] = Field(default_factory=list)
    sources: List[EvidenceSource] = Field(default_factory=list)
    mode: Literal["FULL_RAG", "SEARCH_ONLY_FALLBACK"]


class _SearchQueryPlan(BaseModel):
    """Internal structured output schema for LLM query extraction."""

    queries: List[str] = Field(default_factory=list)


def is_valid_http_url(url: str) -> bool:
    """Return True only when ``url`` is an http(s) URL with a valid network domain."""
    try:
        candidate = (url or "").strip()
        if not candidate or any(ch.isspace() for ch in candidate):
            return False
        parsed = urlparse(candidate)
        return (
            parsed.scheme in {"http", "https"}
            and bool(parsed.netloc)
            and "." in parsed.netloc
        )
    except Exception:
        return False


def unwrap_redirect_url(url: str) -> str:
    """Decode search-engine redirect wrappers (Yahoo ``RU=`` / DDG ``uddg=``)."""
    candidate = (url or "").strip()
    if not candidate:
        return ""

    try:
        parsed = urlparse(candidate)
        host = parsed.netloc.lower()
        query_params = parse_qs(parsed.query)

        # Yahoo search redirect wrapper: query ?RU=... or path .../RU=<encoded>/RK=...
        if "yahoo.com" in host or "RU=" in candidate:
            if "RU" in query_params and query_params["RU"]:
                decoded = unquote(query_params["RU"][0]).strip()
                if is_valid_http_url(decoded):
                    return decoded
            match = _YAHOO_RU_RE.search(parsed.path or candidate)
            if match:
                decoded = unquote(match.group(1)).strip()
                if is_valid_http_url(decoded):
                    return decoded

        # DuckDuckGo redirect wrapper: /l/?uddg=<encoded>
        if "duckduckgo.com" in host and "uddg" in query_params and query_params["uddg"]:
            decoded = unquote(query_params["uddg"][0]).strip()
            if is_valid_http_url(decoded):
                return decoded
    except Exception:
        pass

    return candidate


def _normalize_url(url: str) -> str:
    """Normalize a valid URL for deduplication and matching."""
    return (url or "").strip().rstrip("/")


def _parse_domain(url: str) -> str:
    """Extract clean hostname from a validated URL."""
    try:
        netloc = urlparse((url or "").strip()).netloc.lower()
        return netloc.removeprefix("www.")
    except Exception:
        return ""


def _normalize_keyword(token: str) -> str:
    """Normalize basic plural suffixes so e.g. 'rates' matches 'rate'."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def extract_content_keywords(text: str) -> Set[str]:
    """Extract normalized non-filler content keywords (length >= 3) for relevance filtering."""
    tokens = _WORD_RE.findall((text or "").lower())
    keywords: Set[str] = set()
    for tok in tokens:
        if len(tok) < 3 or tok in _FILLER_WORDS:
            continue
        norm = _normalize_keyword(tok)
        if norm not in _FILLER_WORDS:
            keywords.add(norm)
    return keywords


def _sanitize_focused_query(raw: str, min_words: int = 4, max_words: int = 7) -> str:
    """Extract a focused 4–7 word keyword/entity query by stripping filler words."""
    cleaned = _CLEAN_QUERY_RE.sub(" ", raw or "")
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    words = cleaned.split()
    focused: List[str] = []
    seen_lower: Set[str] = set()
    for word in words:
        low = word.lower()
        if low in _FILLER_WORDS or len(low) < 2:
            continue
        if low not in seen_lower:
            seen_lower.add(low)
            focused.append(word)
        if len(focused) >= max_words:
            break

    # Fall back to raw non-stopword/leading terms if aggressive filtering left too few words
    if len(focused) < min_words:
        for word in words:
            low = word.lower()
            if low not in seen_lower and len(low) >= 2:
                seen_lower.add(low)
                focused.append(word)
            if len(focused) >= min_words:
                break

    return " ".join(focused[:max_words])


def _build_fallback_queries(article_text: str, headline: str = "") -> List[str]:
    """Deterministically build 1–2 concise 4–7 word web search queries."""
    stripped = strip_datelines_and_publishers(article_text or "").strip()
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]

    lead_headline = strip_datelines_and_publishers(headline).strip() if headline else ""
    if not lead_headline and lines:
        lead_headline = lines[0]

    queries: List[str] = []
    q1 = _sanitize_focused_query(lead_headline, min_words=4, max_words=7)
    if q1:
        queries.append(q1)

    body_text = " ".join(lines[1:]) if len(lines) > 1 else stripped
    sentences = _SENTENCE_SPLIT_RE.split(body_text)
    for sent in sentences:
        candidate = _sanitize_focused_query(sent, min_words=4, max_words=7)
        if candidate and candidate.lower() != q1.lower() and len(candidate.split()) >= 4:
            queries.append(candidate)
            break

    return queries[:2]


def _is_not_found_error(exc: Exception) -> bool:
    """Return True if an exception indicates a 404 / NOT_FOUND model error."""
    msg = str(exc).lower()
    return "404" in msg or "not_found" in msg or "not found" in msg


def _format_friendly_api_error(provider: str, exc: Exception) -> str:
    """Translate raw SDK/HTTP exceptions into concise user-friendly notices."""
    msg = str(exc).lower()
    if "429" in msg or "quota" in msg or "rate" in msg or "resource_exhausted" in msg:
        return f"Rate limit or quota reached for {provider}. Please try again shortly or switch providers."
    if "401" in msg or "403" in msg or "unauthorized" in msg or "api_key" in msg or "invalid api" in msg:
        return f"Authentication failed for {provider}. Please verify your API key in API Key Settings."
    if "timeout" in msg or "timed out" in msg:
        return f"{provider} verification timed out after {LLM_TIMEOUT_SECONDS} seconds."
    if _is_not_found_error(exc):
        return f"The configured {provider} model is currently unavailable."
    return f"{provider} AI verification encountered a temporary service error."


def _extract_queries_with_gemini(
    article_text: str,
    api_key: str,
    model: str = GEMINI_MODEL,
) -> List[str]:
    """Use Gemini to extract 1–2 concise 4–7 word search queries with fallback."""
    snippet = strip_datelines_and_publishers(article_text or "")[:1800]
    if not snippet.strip():
        return []

    def _call(target_model: str) -> _SearchQueryPlan:
        client = genai.Client(api_key=api_key, http_options={"timeout": LLM_TIMEOUT_MS})
        response = client.models.generate_content(
            model=target_model,
            contents=(
                "Extract 1 or 2 concise, neutral web search queries (4 to 7 words each) "
                "using only key entities and the core factual claim to verify this excerpt:\n\n"
                f"{snippet}"
            ),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_SearchQueryPlan,
                temperature=0.0,
            ),
        )
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, _SearchQueryPlan):
            return parsed
        if isinstance(parsed, dict):
            return _SearchQueryPlan.model_validate(parsed)
        return _SearchQueryPlan.model_validate_json(response.text)

    try:
        try:
            plan = _call(model)
        except Exception as exc:
            if _is_not_found_error(exc) and model != GEMINI_FALLBACK_MODEL:
                plan = _call(GEMINI_FALLBACK_MODEL)
            else:
                raise

        cleaned = [_sanitize_focused_query(q, min_words=3, max_words=7) for q in plan.queries if q and q.strip()]
        return [q for q in cleaned if q][:2]
    except Exception as exc:
        logger.debug("Gemini query extraction failed; using fallback (%s).", exc)
        return []


def _collect_valid_sources(
    raw_items: Any,
    sources: List[EvidenceSource],
    seen_urls: Set[str],
    max_results: int,
    claim_keywords: Set[str],
) -> None:
    """Unwrap redirect URLs, validate http(s), filter low-overlap noise, and append."""
    if not isinstance(raw_items, (list, tuple)):
        return
    require_overlap = len(claim_keywords) >= 2

    for item in raw_items:
        if len(sources) >= max_results:
            break
        if not isinstance(item, dict):
            continue

        raw_url = str(item.get("url") or item.get("href") or "").strip()
        resolved_url = unwrap_redirect_url(raw_url)
        if not is_valid_http_url(resolved_url):
            continue

        norm_url = _normalize_url(resolved_url)
        if norm_url in seen_urls:
            continue

        domain = _parse_domain(resolved_url)
        if not domain:
            continue

        title = _WS_RE.sub(" ", str(item.get("title") or "Untitled Source")).strip()
        snippet = _WS_RE.sub(" ", str(item.get("body") or item.get("snippet") or "")).strip()

        if require_overlap:
            source_keywords = extract_content_keywords(f"{title} {snippet}")
            if len(source_keywords & claim_keywords) < 2:
                continue

        seen_urls.add(norm_url)
        sources.append(
            EvidenceSource(
                title=title,
                url=resolved_url,
                domain=domain,
                snippet=snippet,
            )
        )


def search_live_evidence(
    article_text: str,
    headline: str = "",
    max_results: int = MAX_SEARCH_RESULTS,
    api_key: Optional[str] = None,
    provider: str = DEFAULT_LLM_PROVIDER,
) -> List[EvidenceSource]:
    """Retrieve live web evidence sources via DuckDuckGo (ddgs).

    Queries ``DDGS(timeout=10).news(...)`` first and supplements with
    ``DDGS(timeout=10).text(..., backend="duckduckgo")`` (falling back to
    ``backend="auto"`` if empty). Unwraps redirect URLs (such as Yahoo ``RU=``),
    validates ``http(s)://`` URLs, and discards low-overlap irrelevant results.
    """
    if not (article_text or "").strip() and not (headline or "").strip():
        return []

    queries: List[str] = []
    if provider == "Google Gemini" and api_key and api_key.strip():
        queries = _extract_queries_with_gemini(article_text, api_key=api_key.strip())
    if not queries:
        queries = _build_fallback_queries(article_text, headline=headline)
    if not queries:
        return []

    claim_keywords = extract_content_keywords(
        strip_datelines_and_publishers(f"{headline} {article_text[:900]}")
    )

    sources: List[EvidenceSource] = []
    seen_urls: Set[str] = set()

    for query in queries:
        if len(sources) >= max_results:
            break

        try:
            news_results = DDGS(timeout=SEARCH_TIMEOUT_SECONDS).news(query, max_results=5)
            _collect_valid_sources(news_results, sources, seen_urls, max_results, claim_keywords)
        except Exception as exc:
            logger.warning("Live news search failed for query '%s': %s", query, exc)

        if len(sources) >= max_results:
            break

        try:
            text_results = DDGS(timeout=SEARCH_TIMEOUT_SECONDS).text(
                query, backend="duckduckgo", max_results=5
            )
            if not isinstance(text_results, (list, tuple)) or len(text_results) == 0:
                text_results = DDGS(timeout=SEARCH_TIMEOUT_SECONDS).text(
                    query, backend="auto", max_results=5
                )
            _collect_valid_sources(text_results, sources, seen_urls, max_results, claim_keywords)
        except Exception as exc:
            logger.warning("Live web text search failed for query '%s': %s", query, exc)

    return sources


def _format_evidence_block(sources: List[EvidenceSource]) -> str:
    """Format retrieved evidence sources into numbered lines with exact URLs."""
    lines: List[str] = []
    for idx, src in enumerate(sources, start=1):
        lines.append(f"[{idx}] {src.title} | URL: {src.url} | Snippet: {src.snippet}")
    return "\n".join(lines)


def _sanitize_source_urls(raw_urls: List[str], sources: List[EvidenceSource]) -> List[str]:
    """Keep only valid http(s) URLs matching retrieved sources (or domain-only matches)."""
    exact_map: Dict[str, str] = {_normalize_url(src.url): src.url for src in sources}
    domain_map: Dict[str, str] = {}
    for src in sources:
        domain_map.setdefault(src.domain.lower(), src.url)

    sanitized: List[str] = []
    seen: Set[str] = set()

    for raw in raw_urls:
        cand = (raw or "").strip()
        if not cand:
            continue

        resolved: Optional[str] = None
        if is_valid_http_url(cand):
            norm = _normalize_url(cand)
            if norm in exact_map:
                resolved = exact_map[norm]
            else:
                parsed = urlparse(cand)
                cand_domain = _parse_domain(cand)
                if parsed.path in {"", "/"} and not parsed.query and cand_domain in domain_map:
                    resolved = domain_map[cand_domain]
        else:
            plain_domain = cand.lower().removeprefix("www.").strip("/")
            if plain_domain in domain_map:
                resolved = domain_map[plain_domain]

        if resolved and resolved not in seen:
            seen.add(resolved)
            sanitized.append(resolved)

    return sanitized


def _fallback_report(sources: List[EvidenceSource], summary: str) -> FactCheckReport:
    """Construct a safe SEARCH_ONLY_FALLBACK report."""
    return FactCheckReport(
        overall_verdict="UNVERIFIED",
        factual_confidence=0.0,
        summary=summary,
        claims=[],
        sources=sources,
        mode="SEARCH_ONLY_FALLBACK",
    )


def _parse_json_report(raw_text: str) -> FactCheckReport:
    """Parse raw JSON text (stripping optional markdown fences) into FactCheckReport."""
    cleaned = _CODE_FENCE_RE.sub("", (raw_text or "").strip()).strip()
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return FactCheckReport.model_validate_json(cleaned)


def _call_gemini_structured(
    api_key: str,
    model: str,
    system_instruction: str,
    prompt: str,
) -> FactCheckReport:
    """Execute structured RAG verification via google-genai, retrying once on 404/NOT_FOUND."""

    def _invoke(target_model: str) -> FactCheckReport:
        client = genai.Client(api_key=api_key, http_options={"timeout": LLM_TIMEOUT_MS})
        response = client.models.generate_content(
            model=target_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=FactCheckReport,
                temperature=0.1,
            ),
        )
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, FactCheckReport):
            return parsed
        if isinstance(parsed, dict):
            return FactCheckReport.model_validate(parsed)
        return _parse_json_report(response.text)

    try:
        return _invoke(model)
    except Exception as exc:
        if _is_not_found_error(exc) and model != GEMINI_FALLBACK_MODEL:
            logger.info(
                "Gemini model '%s' returned 404/NOT_FOUND; retrying with '%s'.",
                model,
                GEMINI_FALLBACK_MODEL,
            )
            return _invoke(GEMINI_FALLBACK_MODEL)
        raise


def _call_openai_compatible_structured(
    endpoint: str,
    api_key: str,
    model: str,
    system_instruction: str,
    prompt: str,
) -> FactCheckReport:
    """Execute structured RAG verification via OpenAI or Groq chat completions REST API."""
    json_contract = (
        "\n\nRespond ONLY with a valid JSON object matching keys: "
        "overall_verdict (VERIFIED|FALSE|MISLEADING|UNVERIFIED), "
        "factual_confidence (float 0.0-1.0), summary (string), "
        "claims (list of {claim, status, explanation, source_urls}), "
        "sources (empty list), mode (\"FULL_RAG\")."
    )
    payload: Dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_instruction + json_contract},
            {"role": "user", "content": prompt},
        ],
    }
    resp = requests.post(
        endpoint,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=LLM_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    data = resp.json()
    raw_content = data["choices"][0]["message"]["content"]
    return _parse_json_report(raw_content)


def _call_anthropic_structured(
    endpoint: str,
    api_key: str,
    model: str,
    system_instruction: str,
    prompt: str,
) -> FactCheckReport:
    """Execute structured RAG verification via Anthropic Messages REST API."""
    json_contract = (
        "\n\nRespond ONLY with a raw JSON object (no prose or markdown fences) containing: "
        "overall_verdict (VERIFIED|FALSE|MISLEADING|UNVERIFIED), "
        "factual_confidence (float 0.0-1.0), summary (string), "
        "claims (list of {claim, status, explanation, source_urls}), "
        "sources (empty list), mode (\"FULL_RAG\")."
    )
    payload: Dict[str, Any] = {
        "model": model,
        "max_tokens": 1400,
        "temperature": 0.1,
        "system": system_instruction + json_contract,
        "messages": [{"role": "user", "content": prompt}],
    }
    resp = requests.post(
        endpoint,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json=payload,
        timeout=LLM_TIMEOUT_SECONDS,
    )
    resp.raise_for_status()
    data = resp.json()
    text_blocks = [
        block.get("text", "")
        for block in data.get("content", [])
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    return _parse_json_report("\n".join(text_blocks))


def verify_claims_with_rag(
    article_text: str,
    sources: Optional[List[EvidenceSource]] = None,
    headline: str = "",
    provider: str = DEFAULT_LLM_PROVIDER,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> FactCheckReport:
    """Verify factual claims in an article against live web search evidence.

    Routes verification to the selected LLM provider (``Google Gemini``,
    ``OpenAI``, ``Anthropic Claude``, or ``Groq (Fast Llama 3.3)``) with a
    hard 30s timeout, automatic ``gemini-3.8-flash`` retry on Gemini 404,
    and user-friendly error fallbacks.
    """
    provider_meta = LLM_PROVIDERS.get(provider)
    if provider_meta is None:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    effective_key = (
        api_key.strip()
        if isinstance(api_key, str) and api_key.strip()
        else get_llm_api_key(provider=provider)
    )
    selected_model = model or provider_meta["model"]
    env_var = provider_meta["env_var"]

    if sources is None:
        sources = search_live_evidence(
            article_text=article_text,
            headline=headline,
            max_results=MAX_SEARCH_RESULTS,
            api_key=effective_key,
            provider=provider,
        )
    else:
        sources = [s for s in sources if is_valid_http_url(s.url)]

    if not effective_key:
        if sources:
            summary = (
                f"Retrieved {len(sources)} live web source(s) via search. "
                f"Add a {provider} API key ({env_var}) in API Key Settings (or .env) "
                "to enable AI claim-by-claim synthesis and factual verdict scoring."
            )
        else:
            summary = (
                f"No {provider} API key ({env_var}) configured and live web search returned no matching sources. "
                "Add an API key in API Key Settings to enable full RAG fact-checking."
            )
        return _fallback_report(sources=sources, summary=summary)

    if not sources:
        return FactCheckReport(
            overall_verdict="UNVERIFIED",
            factual_confidence=0.0,
            summary=(
                "Live web search returned no relevant sources matching this article's claims, so "
                "they could not be independently verified or refuted."
            ),
            claims=[],
            sources=[],
            mode="FULL_RAG",
        )

    today_str = date.today().isoformat()
    cleaned_article = strip_datelines_and_publishers(article_text or "").strip()[:5000]
    evidence_block = _format_evidence_block(sources)

    system_instruction = (
        "You are an objective, evidence-bound fact-checking analyst. "
        "Verify factual claims in the submitted article strictly against the provided "
        "live web search snippets. Never rely on unstated assumptions or invent URLs. "
        "For every claim's source_urls list, copy exact https:// or http:// URLs verbatim "
        "from the numbered Retrieved Web Evidence sources (or leave source_urls as an empty "
        "list [] if no retrieved source supports or refutes the claim). "
        "If the retrieved snippets do not clearly confirm or refute a claim, mark it UNVERIFIED. "
        "Use FALSE when credible retrieved sources directly contradict the core claims, "
        "MISLEADING when facts are distorted or taken out of context, VERIFIED when "
        "multiple retrieved snippets corroborate the core claims, and UNVERIFIED when "
        "evidence is insufficient."
    )

    prompt = (
        f"Today's date: {today_str}\n\n"
        f"Article Headline: {headline or '(derived from article)'}\n\n"
        f"Article Text:\n{cleaned_article}\n\n"
        f"Retrieved Web Evidence:\n{evidence_block}\n\n"
        "Extract up to 5 key factual claims from the article, assess each claim against "
        "the retrieved web evidence, copy exact source URLs verbatim into source_urls "
        "(or [] if none match), and provide an overall factual verdict, confidence score "
        "(0.0 to 1.0), and concise summary."
    )

    try:
        if provider == "Google Gemini":
            report = _call_gemini_structured(
                api_key=effective_key,
                model=selected_model,
                system_instruction=system_instruction,
                prompt=prompt,
            )
        elif provider in {"OpenAI", "Groq (Fast Llama 3.3)"}:
            report = _call_openai_compatible_structured(
                endpoint=provider_meta["endpoint"],
                api_key=effective_key,
                model=selected_model,
                system_instruction=system_instruction,
                prompt=prompt,
            )
        elif provider == "Anthropic Claude":
            report = _call_anthropic_structured(
                endpoint=provider_meta["endpoint"],
                api_key=effective_key,
                model=selected_model,
                system_instruction=system_instruction,
                prompt=prompt,
            )
        else:  # pragma: no cover - guarded above
            raise ValueError(f"Unsupported LLM provider: {provider}")

        sanitized_claims = [
            ClaimVerification(
                claim=c.claim,
                status=c.status,
                explanation=c.explanation,
                source_urls=_sanitize_source_urls(c.source_urls, sources),
            )
            for c in report.claims
        ]

        return FactCheckReport(
            overall_verdict=report.overall_verdict,
            factual_confidence=float(min(max(report.factual_confidence, 0.0), 1.0)),
            summary=report.summary,
            claims=sanitized_claims,
            sources=sources,
            mode="FULL_RAG",
        )
    except Exception as exc:
        logger.warning("%s RAG verification failed: %s", provider, exc)
        friendly = _format_friendly_api_error(provider, exc)
        return _fallback_report(
            sources=sources,
            summary=(
                f"Retrieved {len(sources)} live web source(s). {friendly} "
                "Review the retrieved web sources below."
            ),
        )
