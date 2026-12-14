"""Unit tests for the v3.0 Live Web-Search RAG Fact-Checker (`src/fact_checker.py`)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from src.config import GEMINI_FALLBACK_MODEL, GEMINI_MODEL, get_gemini_api_key, get_llm_api_key
from src.fact_checker import (
    ClaimVerification,
    EvidenceSource,
    FactCheckReport,
    _build_fallback_queries,
    search_live_evidence,
    unwrap_redirect_url,
    verify_claims_with_rag,
)


class TestGeminiKeyResolution:
    """Tests for `get_gemini_api_key` lookup order."""

    def test_prefers_explicit_session_key_over_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "env-key-value")
        assert get_gemini_api_key("  user-session-key  ") == "user-session-key"

    def test_falls_back_to_env_when_no_session_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "env-key-only")
        assert get_gemini_api_key() == "env-key-only"

    def test_returns_none_when_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        assert get_gemini_api_key() is None

    @pytest.mark.parametrize(
        "provider,env_var",
        [
            ("Google Gemini", "GEMINI_API_KEY"),
            ("OpenAI", "OPENAI_API_KEY"),
            ("Anthropic Claude", "ANTHROPIC_API_KEY"),
            ("Groq (Fast Llama 3.3)", "GROQ_API_KEY"),
        ],
    )
    def test_get_llm_api_key_resolves_all_providers(
        self, monkeypatch: pytest.MonkeyPatch, provider: str, env_var: str
    ) -> None:
        monkeypatch.setenv(env_var, f"test-{env_var}")
        assert get_llm_api_key(provider) == f"test-{env_var}"
        assert get_llm_api_key(provider, session_key="  override-key  ") == "override-key"


class TestLiveEvidenceSearch:
    """Mocked tests for `search_live_evidence` using DDGS."""

    def test_search_live_evidence_parses_and_deduplicates_results(self) -> None:
        fake_results = [
            {
                "title": "Federal Reserve Holds Interest Rates Steady",
                "href": "https://www.reuters.com/markets/fed-holds-rates",
                "body": "The Federal Reserve kept its benchmark rate unchanged on Wednesday.",
            },
            {
                "title": "Duplicate Reuters Link",
                "href": "https://www.reuters.com/markets/fed-holds-rates",
                "body": "Duplicate entry should be filtered out.",
            },
            {
                "title": "AP Coverage: Federal Reserve Interest Rate Decision",
                "href": "https://apnews.com/article/fed-rate-decision",
                "body": "Policymakers held interest rates steady amid cooling inflation.",
            },
        ]
        mock_ddgs_instance = Mock()
        mock_ddgs_instance.news.return_value = []
        mock_ddgs_instance.text.return_value = fake_results

        with patch("src.fact_checker.DDGS", return_value=mock_ddgs_instance):
            sources = search_live_evidence(
                article_text="WASHINGTON (Reuters) - The Federal Reserve voted to hold rates steady.",
                headline="Federal Reserve Holds Interest Rates Steady",
                max_results=5,
            )

        assert len(sources) == 2
        assert all(isinstance(s, EvidenceSource) for s in sources)
        assert sources[0].domain == "reuters.com"
        assert sources[1].domain == "apnews.com"
        assert "unchanged" in sources[0].snippet

    def test_search_live_evidence_filters_invalid_and_non_http_urls(self) -> None:
        news_items = [
            {
                "title": "Empty URL Item",
                "url": "",
                "body": "Should be discarded.",
            },
            {
                "title": "WEB Tag Item",
                "url": "WEB",
                "body": "Should be discarded.",
            },
            {
                "title": "Valid News Item: Central Banks Hold Inflation Target",
                "url": "https://www.bbc.com/news/world-12345",
                "body": "Global central banks discuss inflation targets this week.",
            },
        ]
        text_items = [
            {
                "title": "Javascript Scheme",
                "href": "javascript:alert(1)",
                "body": "Central banks inflation unsafe scheme should be rejected.",
            },
            {
                "title": "Relative Path",
                "href": "/article/local-only",
                "body": "Central banks inflation relative path without domain should be rejected.",
            },
            {
                "title": "Valid Text Supplement on Central Banks",
                "href": "http://apnews.com/article/economy-789",
                "body": "Central banks and inflation targets remain steady.",
            },
        ]
        mock_ddgs_instance = Mock()
        mock_ddgs_instance.news.return_value = news_items
        mock_ddgs_instance.text.return_value = text_items

        with patch("src.fact_checker.DDGS", return_value=mock_ddgs_instance):
            sources = search_live_evidence(
                article_text="Global central banks discuss inflation targets.",
                headline="Central Banks Inflation",
                max_results=6,
            )

        assert [s.url for s in sources] == [
            "https://www.bbc.com/news/world-12345",
            "http://apnews.com/article/economy-789",
        ]
        assert [s.domain for s in sources] == ["bbc.com", "apnews.com"]

    def test_unwrap_yahoo_ru_redirect_url_and_focused_queries(self) -> None:
        yahoo_redirect = (
            "https://r.search.yahoo.com/_ylt=Awr9/RV=2/RE=1700000000/RO=10/"
            "RU=https%3a%2f%2fwww.reuters.com%2fworld%2firs-digital-wallet-rule/RK=2/RS=abc"
        )
        assert (
            unwrap_redirect_url(yahoo_redirect)
            == "https://www.reuters.com/world/irs-digital-wallet-rule"
        )

        mock_ddgs_instance = Mock()
        mock_ddgs_instance.news.return_value = [
            {
                "title": "IRS Clarifies Digital Wallet Tax Reporting Rules",
                "url": yahoo_redirect,
                "body": "Federal officials did not enact a $750 Venmo wallet transfer tax.",
            }
        ]
        mock_ddgs_instance.text.return_value = []

        with patch("src.fact_checker.DDGS", return_value=mock_ddgs_instance):
            sources = search_live_evidence(
                article_text="IRS announces mandatory $750 digital wallet tax on Venmo transfers.",
                headline="IRS Digital Wallet Tax Venmo",
            )

        assert len(sources) == 1
        assert sources[0].url == "https://www.reuters.com/world/irs-digital-wallet-rule"
        assert sources[0].domain == "reuters.com"

        queries = _build_fallback_queries(
            "BREAKING EXCLUSIVE! The IRS secretly announced a mandatory $750 digital wallet tax on Venmo transfers starting Monday.",
            headline="URGENT WARNING: IRS Announces Mandatory $750 Digital Wallet Tax On Venmo",
        )
        assert len(queries) >= 1
        assert all(4 <= len(q.split()) <= 7 for q in queries)

    def test_search_live_evidence_filters_irrelevant_low_overlap_results(self) -> None:
        mock_ddgs_instance = Mock()
        mock_ddgs_instance.news.return_value = [
            {
                "title": "Premier League Transfer Rumors And Weekend Match Scores",
                "url": "https://sports.example.com/football-scores",
                "body": "Fans celebrated a dramatic stoppage-time goal in London.",
            },
            {
                "title": "IRS Addresses Viral $750 Venmo Tax Rumors",
                "url": "https://apnews.com/article/irs-venmo-tax-rumor",
                "body": "Fact-checkers confirmed no $750 Venmo digital wallet fee exists.",
            },
        ]
        mock_ddgs_instance.text.return_value = []

        with patch("src.fact_checker.DDGS", return_value=mock_ddgs_instance):
            sources = search_live_evidence(
                article_text="IRS announces mandatory $750 digital wallet tax on Venmo transfers.",
                headline="IRS $750 Digital Wallet Tax On Venmo",
            )

        assert len(sources) == 1
        assert sources[0].url == "https://apnews.com/article/irs-venmo-tax-rumor"

    def test_search_live_evidence_handles_network_failure_gracefully(self) -> None:
        mock_ddgs_instance = Mock()
        mock_ddgs_instance.news.side_effect = TimeoutError("Simulated news timeout")
        mock_ddgs_instance.text.side_effect = TimeoutError("Simulated search timeout")

        with patch("src.fact_checker.DDGS", return_value=mock_ddgs_instance):
            sources = search_live_evidence(
                article_text="Breaking news report about global markets.",
                headline="Global Markets Update",
            )

        assert sources == []


class TestRagClaimVerification:
    """Mocked tests for `verify_claims_with_rag` and fallback behavior."""

    def test_verify_claims_with_rag_parses_pydantic_report(self) -> None:
        retrieved = [
            EvidenceSource(
                title="Fed Holds Benchmark Rate",
                url="https://www.reuters.com/markets/fed-holds-rates",
                domain="reuters.com",
                snippet="The Federal Reserve left interest rates unchanged on Wednesday.",
            ),
            EvidenceSource(
                title="Inflation Moderates in Q4",
                url="https://apnews.com/article/inflation-q4",
                domain="apnews.com",
                snippet="Consumer price increases slowed over the past two quarters.",
            ),
        ]

        llm_payload = {
            "overall_verdict": "VERIFIED",
            "factual_confidence": 0.91,
            "summary": "Live Reuters and AP reports corroborate that the Federal Reserve held benchmark rates steady.",
            "claims": [
                {
                    "claim": "The Federal Reserve voted to keep its benchmark interest rate unchanged.",
                    "status": "VERIFIED",
                    "explanation": "Confirmed by Reuters reporting on Wednesday's policy decision.",
                    "source_urls": [
                        "https://www.reuters.com/markets/fed-holds-rates",
                        "https://invented-hallucinated-url.example/fake",
                    ],
                }
            ],
            "sources": [],
            "mode": "FULL_RAG",
        }

        mock_client = Mock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            parsed=None,
            text=json.dumps(llm_payload),
        )

        with patch("src.fact_checker.genai.Client", return_value=mock_client) as mock_client_cls:
            report = verify_claims_with_rag(
                article_text="The Federal Reserve voted on Wednesday to keep its benchmark rate unchanged.",
                sources=retrieved,
                headline="Fed Holds Benchmark Rate",
                api_key="test-gemini-key",
            )

        mock_client_cls.assert_called_once_with(
            api_key="test-gemini-key", http_options={"timeout": 30_000}
        )
        assert isinstance(report, FactCheckReport)
        assert report.mode == "FULL_RAG"
        assert report.overall_verdict == "VERIFIED"
        assert report.factual_confidence == pytest.approx(0.91)
        assert len(report.claims) == 1
        assert isinstance(report.claims[0], ClaimVerification)
        assert report.claims[0].status == "VERIFIED"
        # Hallucinated/unretrieved URL must be filtered out; real retrieved URL kept
        assert report.claims[0].source_urls == ["https://www.reuters.com/markets/fed-holds-rates"]
        assert report.sources == retrieved

    def test_verify_claims_sanitizes_invalid_and_maps_domain_only_urls(self) -> None:
        retrieved = [
            EvidenceSource(
                title="Fed Holds Benchmark Rate",
                url="https://www.reuters.com/markets/fed-holds-rates",
                domain="reuters.com",
                snippet="The Federal Reserve left interest rates unchanged.",
            ),
            EvidenceSource(
                title="Inflation Moderates",
                url="https://apnews.com/article/inflation-q4",
                domain="apnews.com",
                snippet="Inflation eased in Q4.",
            ),
        ]
        llm_payload = {
            "overall_verdict": "MISLEADING",
            "factual_confidence": 0.72,
            "summary": "Mixed support across claims.",
            "claims": [
                {
                    "claim": "Rates remained steady.",
                    "status": "VERIFIED",
                    "explanation": "Supported by Reuters and AP.",
                    "source_urls": [
                        "",
                        "WEB",
                        "https://www.reuters.com/",
                        "apnews.com",
                        "https://reuters.com/invented-other-path",
                    ],
                },
                {
                    "claim": "Unverified claim with no matching source.",
                    "status": "UNVERIFIED",
                    "explanation": "No evidence found.",
                    "source_urls": ["", "No URL loaded", "https://hallucinated.site/x"],
                },
            ],
            "sources": [],
            "mode": "FULL_RAG",
        }
        mock_client = Mock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            parsed=None, text=json.dumps(llm_payload)
        )

        with patch("src.fact_checker.genai.Client", return_value=mock_client):
            report = verify_claims_with_rag(
                article_text="Rates remained steady while something unverified happened.",
                sources=retrieved,
                api_key="test-key",
            )

        assert report.claims[0].source_urls == [
            "https://www.reuters.com/markets/fed-holds-rates",
            "https://apnews.com/article/inflation-q4",
        ]
        assert report.claims[1].source_urls == []

    def test_verify_claims_fallback_when_api_key_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        fake_results = [
            {
                "title": "WHO Fact Check on Water Safety",
                "href": "https://www.who.int/news/water-safety",
                "body": "Municipal water supplies do not contain microchips.",
            }
        ]
        mock_ddgs_instance = Mock()
        mock_ddgs_instance.text.return_value = fake_results

        with patch("src.fact_checker.get_llm_api_key", return_value=None), patch(
            "src.fact_checker.DDGS", return_value=mock_ddgs_instance
        ):
            report = verify_claims_with_rag(
                article_text="Secret cabal puts microchips inside municipal tap water.",
                headline="Microchips Found in Tap Water",
            )

        assert report.mode == "SEARCH_ONLY_FALLBACK"
        assert report.overall_verdict == "UNVERIFIED"
        assert report.factual_confidence == 0.0
        assert report.claims == []
        assert len(report.sources) == 1
        assert report.sources[0].domain == "who.int"
        assert "Gemini API key" in report.summary

    def test_verify_claims_degrades_gracefully_on_gemini_exception(self) -> None:
        retrieved = [
            EvidenceSource(
                title="Fact Check Source",
                url="https://apnews.com/article/fact-check",
                domain="apnews.com",
                snippet="Official records contradict the viral rumor.",
            )
        ]
        mock_client = Mock()
        mock_client.models.generate_content.side_effect = RuntimeError(
            "{'error': {'code': 429, 'message': 'API quota exceeded'}}"
        )

        with patch("src.fact_checker.genai.Client", return_value=mock_client):
            report = verify_claims_with_rag(
                article_text="Viral rumor claims election machines run on satellite chips.",
                sources=retrieved,
                api_key="test-key",
            )

        assert report.mode == "SEARCH_ONLY_FALLBACK"
        assert report.overall_verdict == "UNVERIFIED"
        assert report.sources == retrieved
        assert "Rate limit or quota reached" in report.summary
        assert "{'error':" not in report.summary

    def test_gemini_default_model_and_404_fallback_to_gemini_3_8_flash(self) -> None:
        assert GEMINI_MODEL == "gemini-3.5-flash-lite"
        assert GEMINI_FALLBACK_MODEL == "gemini-3.8-flash"

        retrieved = [
            EvidenceSource(
                title="Fed Holds Benchmark Rate",
                url="https://www.reuters.com/markets/fed-holds-rates",
                domain="reuters.com",
                snippet="The Federal Reserve left interest rates unchanged.",
            )
        ]
        success_payload = json.dumps(
            {
                "overall_verdict": "VERIFIED",
                "factual_confidence": 0.9,
                "summary": "Verified after fallback to gemini-3.8-flash.",
                "claims": [],
                "sources": [],
                "mode": "FULL_RAG",
            }
        )

        mock_client = Mock()
        mock_client.models.generate_content.side_effect = [
            RuntimeError("404 NOT_FOUND: model gemini-3.5-flash-lite not found"),
            SimpleNamespace(parsed=None, text=success_payload),
        ]

        with patch("src.fact_checker.genai.Client", return_value=mock_client):
            report = verify_claims_with_rag(
                article_text="The Federal Reserve left interest rates unchanged.",
                sources=retrieved,
                provider="Google Gemini",
                api_key="test-key",
            )

        assert report.mode == "FULL_RAG"
        assert report.overall_verdict == "VERIFIED"
        called_models = [
            call.kwargs["model"]
            for call in mock_client.models.generate_content.call_args_list
        ]
        assert called_models == ["gemini-3.5-flash-lite", "gemini-3.8-flash"]

    @pytest.mark.parametrize(
        "provider,expected_url",
        [
            ("OpenAI", "https://api.openai.com/v1/chat/completions"),
            ("Groq (Fast Llama 3.3)", "https://api.groq.com/openai/v1/chat/completions"),
        ],
    )
    def test_verify_claims_openai_and_groq_rest_parsing(
        self, provider: str, expected_url: str
    ) -> None:
        retrieved = [
            EvidenceSource(
                title="Fed Holds Benchmark Rate",
                url="https://www.reuters.com/markets/fed-holds-rates",
                domain="reuters.com",
                snippet="The Federal Reserve left interest rates unchanged.",
            )
        ]
        fenced_json = (
            "```json\n"
            + json.dumps(
                {
                    "overall_verdict": "VERIFIED",
                    "factual_confidence": 0.88,
                    "summary": f"Verified by {provider} using Reuters snippet.",
                    "claims": [
                        {
                            "claim": "The Federal Reserve kept rates unchanged.",
                            "status": "VERIFIED",
                            "explanation": "Reuters confirms rates were held steady.",
                            "source_urls": ["https://www.reuters.com/markets/fed-holds-rates"],
                        }
                    ],
                    "sources": [],
                    "mode": "FULL_RAG",
                }
            )
            + "\n```"
        )
        mock_resp = Mock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": fenced_json}}]
        }

        with patch("src.fact_checker.requests.post", return_value=mock_resp) as mock_post:
            report = verify_claims_with_rag(
                article_text="The Federal Reserve kept rates unchanged.",
                sources=retrieved,
                provider=provider,
                api_key="test-rest-key",
            )

        assert mock_post.call_args.args[0] == expected_url
        assert mock_post.call_args.kwargs["headers"]["Authorization"] == "Bearer test-rest-key"
        assert report.mode == "FULL_RAG"
        assert report.overall_verdict == "VERIFIED"
        assert report.factual_confidence == pytest.approx(0.88)
        assert len(report.claims) == 1
        assert report.sources == retrieved

    def test_verify_claims_anthropic_rest_parsing(self) -> None:
        retrieved = [
            EvidenceSource(
                title="Fact Check: Water Treatment",
                url="https://apnews.com/article/water-fact-check",
                domain="apnews.com",
                snippet="No evidence supports claims of microchips in municipal tap water.",
            )
        ]
        anthropic_json = json.dumps(
            {
                "overall_verdict": "FALSE",
                "factual_confidence": 0.95,
                "summary": "AP fact-checking directly refutes the microchip claim.",
                "claims": [
                    {
                        "claim": "Microchips are placed in tap water.",
                        "status": "FALSE",
                        "explanation": "AP reporting confirms no microchips exist in tap water.",
                        "source_urls": ["https://apnews.com/article/water-fact-check"],
                    }
                ],
                "sources": [],
                "mode": "FULL_RAG",
            }
        )
        mock_resp = Mock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "content": [{"type": "text", "text": anthropic_json}]
        }

        with patch("src.fact_checker.requests.post", return_value=mock_resp) as mock_post:
            report = verify_claims_with_rag(
                article_text="Microchips are placed in municipal tap water.",
                sources=retrieved,
                provider="Anthropic Claude",
                api_key="sk-ant-test",
            )

        assert mock_post.call_args.args[0] == "https://api.anthropic.com/v1/messages"
        assert mock_post.call_args.kwargs["headers"]["x-api-key"] == "sk-ant-test"
        assert report.mode == "FULL_RAG"
        assert report.overall_verdict == "FALSE"
        assert report.factual_confidence == pytest.approx(0.95)
        assert report.claims[0].status == "FALSE"

    def test_verify_claims_non_gemini_missing_key_falls_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        retrieved = [
            EvidenceSource(
                title="Live Source",
                url="https://example.com/news",
                domain="example.com",
                snippet="Sample snippet.",
            )
        ]
        with patch("src.fact_checker.get_llm_api_key", return_value=None):
            report = verify_claims_with_rag(
                article_text="Test claim text.",
                sources=retrieved,
                provider="OpenAI",
            )

        assert report.mode == "SEARCH_ONLY_FALLBACK"
        assert report.overall_verdict == "UNVERIFIED"
        assert "OPENAI_API_KEY" in report.summary
        assert report.sources == retrieved

    def test_unsupported_provider_raises(self) -> None:
        with pytest.raises(ValueError, match="Unsupported LLM provider"):
            verify_claims_with_rag(
                article_text="Sample article.",
                sources=[],
                provider="UnknownProvider",
            )
