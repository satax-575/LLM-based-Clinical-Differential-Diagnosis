"""
llm/client.py

Production-grade, zero-SDK OpenAI-compatible Cloud LLM client built on httpx.

Features:
- Primary + fallback provider failover (e.g., Groq -> OpenRouter on 429/5xx/timeout)
- Bounded retries with exponential backoff + jitter and Retry-After header support
- Real SSE token-by-token streaming (async generator)
- JSON response_format support with graceful fallback if unsupported by a model
- Explicit connect/read timeouts and proper connection pooling / close()
- Never logs API keys or raw clinical note PHI
- Deterministic mock mode for CI, unit tests, and zero-key UI demos
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import random
import time
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Dict, List, Optional

import httpx

from src.api.metrics_exporter import record_llm_failover
from src.utils.logger import get_logger
from src.utils.settings import (
    DEFAULT_GEMINI_BASE_URL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_BASE_URL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
    Settings,
)

log = get_logger("llm.client")

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_MAX_RETRY_AFTER_S = 10.0

# Async- and thread-safe storage of the provider/model that actually served the
# current task's most recent LLM call (prevents concurrent requests colliding).
_last_used_provider: contextvars.ContextVar[str] = contextvars.ContextVar(
    "llm_last_used_provider", default="unknown"
)
_last_used_model: contextvars.ContextVar[str] = contextvars.ContextVar(
    "llm_last_used_model", default="unknown"
)


class LLMError(RuntimeError):
    """Base exception for cloud LLM failures."""


class LLMConfigurationError(LLMError):
    """Raised when no valid cloud LLM provider/key is configured."""


class LLMRateLimitError(LLMError):
    """Raised when provider rate limits are exhausted across all providers."""


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for a single OpenAI-compatible chat completions endpoint."""

    name: str
    base_url: str
    api_key: str
    model: str
    extra_headers: Dict[str, str] | None = None

    @property
    def chat_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def headers(self) -> Dict[str, str]:
        h = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.extra_headers:
            h.update(self.extra_headers)
        return h


def build_providers_from_settings(settings: Settings) -> List[ProviderConfig]:
    """Resolve ordered list of cloud providers from Settings."""
    provider = settings.llm_provider.lower()
    if provider == "mock":
        return []

    groq_cfg: Optional[ProviderConfig] = None
    if settings.groq_api_key:
        groq_cfg = ProviderConfig(
            name="groq",
            base_url=settings.groq_base_url or DEFAULT_GROQ_BASE_URL,
            api_key=settings.groq_api_key,
            model=settings.groq_model or DEFAULT_GROQ_MODEL,
        )

    gemini_cfg: Optional[ProviderConfig] = None
    if settings.gemini_api_key:
        gemini_cfg = ProviderConfig(
            name="gemini",
            base_url=settings.gemini_base_url or DEFAULT_GEMINI_BASE_URL,
            api_key=settings.gemini_api_key,
            model=settings.gemini_model or DEFAULT_GEMINI_MODEL,
        )

    openrouter_headers: Dict[str, str] = {}
    if settings.openrouter_site_url:
        openrouter_headers["HTTP-Referer"] = settings.openrouter_site_url
    if settings.openrouter_app_name:
        openrouter_headers["X-Title"] = settings.openrouter_app_name

    openrouter_cfg: Optional[ProviderConfig] = None
    if settings.openrouter_api_key:
        openrouter_cfg = ProviderConfig(
            name="openrouter",
            base_url=settings.openrouter_base_url or DEFAULT_OPENROUTER_BASE_URL,
            api_key=settings.openrouter_api_key,
            model=settings.openrouter_model or DEFAULT_OPENROUTER_MODEL,
            extra_headers=openrouter_headers or None,
        )

    if provider == "groq":
        if not groq_cfg:
            raise LLMConfigurationError(
                "LLM_PROVIDER=groq requires GROQ_API_KEY to be set."
            )
        return [p for p in (groq_cfg, gemini_cfg, openrouter_cfg) if p]

    if provider == "gemini":
        if not gemini_cfg:
            raise LLMConfigurationError(
                "LLM_PROVIDER=gemini requires GEMINI_API_KEY to be set."
            )
        return [p for p in (gemini_cfg, openrouter_cfg) if p]

    if provider == "openrouter":
        if not openrouter_cfg:
            raise LLMConfigurationError(
                "LLM_PROVIDER=openrouter requires OPENROUTER_API_KEY to be set."
            )
        return [openrouter_cfg]

    if provider == "openai_compat":
        if not (settings.llm_base_url and settings.llm_api_key and settings.llm_model):
            raise LLMConfigurationError(
                "LLM_PROVIDER=openai_compat requires LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL."
            )
        return [
            ProviderConfig(
                name="openai_compat",
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
                model=settings.llm_model,
            )
        ]

    # provider == "auto": prefer Groq -> Gemini -> OpenRouter
    return [p for p in (groq_cfg, gemini_cfg, openrouter_cfg) if p]


def _compute_backoff(attempt: int, retry_after_header: Optional[str]) -> float:
    """Bounded exponential backoff with jitter, honoring Retry-After if valid."""
    if retry_after_header:
        try:
            delay = float(retry_after_header)
            if 0 < delay <= _MAX_RETRY_AFTER_S:
                return delay
        except ValueError:
            pass
    base = min(0.6 * (2 ** attempt), 6.0)
    return base + random.uniform(0.0, 0.35)


class CloudLLMClient:
    """
    OpenAI-compatible cloud LLM client supporting automatic failover & streaming.

    Parameters
    ----------
    providers : List[ProviderConfig]
        Ordered provider chain (index 0 = primary, rest = fallbacks).
        Empty list with ``mock_mode=True`` runs completely offline.
    timeout_s : float
        Read timeout per HTTP request.
    connect_timeout_s : float
        TCP/TLS connect timeout.
    max_retries : int
        Retries per provider on transient errors before failing over.
    mock_mode : bool
        When True, never sends external HTTP calls.
    """

    def __init__(
        self,
        providers: Optional[List[ProviderConfig]] = None,
        timeout_s: float = 60.0,
        connect_timeout_s: float = 10.0,
        max_retries: int = 2,
        mock_mode: bool = False,
    ):
        self.providers = list(providers or [])
        self.mock_mode = mock_mode
        self.max_retries = max_retries
        self._timeout = httpx.Timeout(
            connect=connect_timeout_s,
            read=timeout_s,
            write=15.0,
            pool=10.0,
        )
        self._sync_client: Optional[httpx.Client] = None
        self._async_client: Optional[httpx.AsyncClient] = None

        if not self.mock_mode and not self.providers:
            raise LLMConfigurationError(
                "No cloud LLM provider configured. Set GROQ_API_KEY, OPENROUTER_API_KEY, "
                "or LLM_PROVIDER=mock."
            )

        if self.mock_mode:
            log.warning("CloudLLMClient initialized in MOCK mode (no external API calls).")
        else:
            chain = " -> ".join(f"{p.name}:{p.model}" for p in self.providers)
            log.info(f"CloudLLMClient ready | providers={chain}")

    @classmethod
    def from_settings(cls, settings: Settings) -> "CloudLLMClient":
        """Build a CloudLLMClient from validated Settings."""
        providers = build_providers_from_settings(settings)
        if settings.llm_provider == "mock":
            return cls(
                providers=[],
                timeout_s=settings.llm_timeout_s,
                connect_timeout_s=settings.llm_connect_timeout_s,
                max_retries=settings.llm_max_retries,
                mock_mode=True,
            )
        if not providers and settings.llm_provider == "auto":
            if settings.env == "prod":
                raise LLMConfigurationError(
                    "ENV=prod requires a cloud LLM API key (GROQ_API_KEY or OPENROUTER_API_KEY)."
                )
            log.warning(
                "No GROQ_API_KEY or OPENROUTER_API_KEY found in dev mode; "
                "falling back to MOCK mode. Set GROQ_API_KEY in .env for real inference."
            )
            return cls(
                providers=[],
                timeout_s=settings.llm_timeout_s,
                connect_timeout_s=settings.llm_connect_timeout_s,
                max_retries=settings.llm_max_retries,
                mock_mode=True,
            )
        return cls(
            providers=providers,
            timeout_s=settings.llm_timeout_s,
            connect_timeout_s=settings.llm_connect_timeout_s,
            max_retries=settings.llm_max_retries,
            mock_mode=False,
        )

    @property
    def primary_provider(self) -> str:
        return "mock" if self.mock_mode else self.providers[0].name

    @property
    def primary_model(self) -> str:
        return "mock" if self.mock_mode else self.providers[0].model

    @property
    def is_configured(self) -> bool:
        return self.mock_mode or bool(self.providers)

    @property
    def last_provider(self) -> str:
        """Actual provider that served this async/thread context's last call."""
        val = _last_used_provider.get()
        return self.primary_provider if val == "unknown" else val

    @property
    def last_model(self) -> str:
        """Actual model that served this async/thread context's last call."""
        val = _last_used_model.get()
        return self.primary_model if val == "unknown" else val

    def _record_served_by(self, provider: ProviderConfig) -> None:
        _last_used_provider.set(provider.name)
        _last_used_model.set(provider.model)

    def _record_failover_if_next(self, idx: int, reason: str) -> None:
        if idx + 1 < len(self.providers):
            record_llm_failover(
                from_provider=self.providers[idx].name,
                to_provider=self.providers[idx + 1].name,
                reason=reason,
            )

    def _get_sync_client(self) -> httpx.Client:
        if self._sync_client is None or self._sync_client.is_closed:
            self._sync_client = httpx.Client(timeout=self._timeout)
        return self._sync_client

    def _get_async_client(self) -> httpx.AsyncClient:
        if self._async_client is None or self._async_client.is_closed:
            self._async_client = httpx.AsyncClient(timeout=self._timeout)
        return self._async_client

    def close(self) -> None:
        if self._sync_client and not self._sync_client.is_closed:
            self._sync_client.close()

    async def aclose(self) -> None:
        self.close()
        if self._async_client and not self._async_client.is_closed:
            await self._async_client.aclose()

    def _build_payload(
        self,
        provider: ProviderConfig,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        stream: bool = False,
        json_mode: bool = False,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": provider.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    @staticmethod
    def _extract_content(body: Dict[str, Any]) -> str:
        choices = body.get("choices") or []
        if not choices:
            raise LLMError("Cloud LLM returned empty choices list.")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            raise LLMError("Cloud LLM response missing text content.")
        return content

    @staticmethod
    def _parse_sse_delta(line: str) -> Optional[str]:
        if not line or not line.startswith("data:"):
            return None
        raw = line[5:].strip()
        if not raw or raw == "[DONE]":
            return None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return None
        choices = payload.get("choices") or []
        if not choices:
            return None
        delta = choices[0].get("delta") or {}
        content = delta.get("content")
        return content if isinstance(content, str) and content else None

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> str:
        """Synchronous chat completion with retries and provider failover."""
        if self.mock_mode:
            raise LLMError("chat() called in mock mode; caller must handle mock responses.")

        client = self._get_sync_client()
        errors: List[str] = []
        saw_rate_limit = False

        for idx, provider in enumerate(self.providers):
            use_json_mode = json_mode
            failover_reason = "error"
            for attempt in range(self.max_retries + 1):
                payload = self._build_payload(
                    provider, messages, temperature, max_tokens, stream=False, json_mode=use_json_mode
                )
                try:
                    resp = client.post(provider.chat_url, headers=provider.headers(), json=payload)
                except httpx.TransportError as exc:
                    err_msg = f"{provider.name} transport error: {type(exc).__name__}"
                    failover_reason = "transport_error"
                    log.warning(f"{err_msg} (attempt {attempt + 1}/{self.max_retries + 1})")
                    errors.append(err_msg)
                    if attempt < self.max_retries:
                        time.sleep(_compute_backoff(attempt, None))
                        continue
                    break

                if resp.status_code == 200:
                    try:
                        content = self._extract_content(resp.json())
                        self._record_served_by(provider)
                        return content
                    except (ValueError, LLMError) as exc:
                        failover_reason = "invalid_body"
                        errors.append(f"{provider.name} invalid JSON body: {exc}")
                        break

                # Some free models reject response_format={"type": "json_object"}; retry once without it
                if resp.status_code == 400 and use_json_mode:
                    log.warning(
                        f"{provider.name} rejected json_mode (HTTP 400); retrying without response_format."
                    )
                    use_json_mode = False
                    continue

                if resp.status_code in _RETRYABLE_STATUS_CODES:
                    if resp.status_code == 429:
                        saw_rate_limit = True
                    failover_reason = f"http_{resp.status_code}"
                    err_msg = f"{provider.name} HTTP {resp.status_code}"
                    log.warning(f"{err_msg} (attempt {attempt + 1}/{self.max_retries + 1})")
                    errors.append(err_msg)
                    if attempt < self.max_retries:
                        time.sleep(_compute_backoff(attempt, resp.headers.get("retry-after")))
                        continue
                    break

                # Non-retryable client error (e.g., 401 bad key, 404 model removed) — failover
                failover_reason = f"http_{resp.status_code}"
                err_msg = f"{provider.name} HTTP {resp.status_code}"
                log.warning(f"{err_msg} — failing over to next provider if available.")
                errors.append(err_msg)
                break
            self._record_failover_if_next(idx, failover_reason)

        detail = "; ".join(errors) or "unknown error"
        if saw_rate_limit:
            raise LLMRateLimitError(f"All cloud LLM providers rate-limited or failed: {detail}")
        raise LLMError(f"All cloud LLM providers failed: {detail}")

    async def achat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1200,
        json_mode: bool = False,
    ) -> str:
        """Async chat completion with retries and provider failover."""
        if self.mock_mode:
            raise LLMError("achat() called in mock mode; caller must handle mock responses.")

        client = self._get_async_client()
        errors: List[str] = []
        saw_rate_limit = False

        for idx, provider in enumerate(self.providers):
            use_json_mode = json_mode
            failover_reason = "error"
            for attempt in range(self.max_retries + 1):
                payload = self._build_payload(
                    provider, messages, temperature, max_tokens, stream=False, json_mode=use_json_mode
                )
                try:
                    resp = await client.post(provider.chat_url, headers=provider.headers(), json=payload)
                except httpx.TransportError as exc:
                    err_msg = f"{provider.name} transport error: {type(exc).__name__}"
                    failover_reason = "transport_error"
                    log.warning(f"{err_msg} (attempt {attempt + 1}/{self.max_retries + 1})")
                    errors.append(err_msg)
                    if attempt < self.max_retries:
                        await asyncio.sleep(_compute_backoff(attempt, None))
                        continue
                    break

                if resp.status_code == 200:
                    try:
                        content = self._extract_content(resp.json())
                        self._record_served_by(provider)
                        return content
                    except (ValueError, LLMError) as exc:
                        failover_reason = "invalid_body"
                        errors.append(f"{provider.name} invalid JSON body: {exc}")
                        break

                if resp.status_code == 400 and use_json_mode:
                    log.warning(
                        f"{provider.name} rejected json_mode (HTTP 400); retrying without response_format."
                    )
                    use_json_mode = False
                    continue

                if resp.status_code in _RETRYABLE_STATUS_CODES:
                    if resp.status_code == 429:
                        saw_rate_limit = True
                    failover_reason = f"http_{resp.status_code}"
                    err_msg = f"{provider.name} HTTP {resp.status_code}"
                    log.warning(f"{err_msg} (attempt {attempt + 1}/{self.max_retries + 1})")
                    errors.append(err_msg)
                    if attempt < self.max_retries:
                        await asyncio.sleep(_compute_backoff(attempt, resp.headers.get("retry-after")))
                        continue
                    break

                failover_reason = f"http_{resp.status_code}"
                err_msg = f"{provider.name} HTTP {resp.status_code}"
                log.warning(f"{err_msg} — failing over to next provider if available.")
                errors.append(err_msg)
                break
            self._record_failover_if_next(idx, failover_reason)

        detail = "; ".join(errors) or "unknown error"
        if saw_rate_limit:
            raise LLMRateLimitError(f"All cloud LLM providers rate-limited or failed: {detail}")
        raise LLMError(f"All cloud LLM providers failed: {detail}")

    async def astream_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1200,
    ) -> AsyncGenerator[str, None]:
        """Async SSE token streaming with provider failover before first token."""
        if self.mock_mode:
            raise LLMError("astream_chat() called in mock mode; caller must handle mock responses.")

        client = self._get_async_client()
        errors: List[str] = []
        saw_rate_limit = False

        for idx, provider in enumerate(self.providers):
            payload = self._build_payload(
                provider, messages, temperature, max_tokens, stream=True, json_mode=False
            )
            emitted_any = False
            failover_reason = "error"
            try:
                async with client.stream(
                    "POST", provider.chat_url, headers=provider.headers(), json=payload
                ) as resp:
                    if resp.status_code != 200:
                        if resp.status_code == 429:
                            saw_rate_limit = True
                        failover_reason = f"http_{resp.status_code}"
                        err_msg = f"{provider.name} stream HTTP {resp.status_code}"
                        log.warning(f"{err_msg} — failing over to next provider if available.")
                        errors.append(err_msg)
                        self._record_failover_if_next(idx, failover_reason)
                        continue

                    async for line in resp.aiter_lines():
                        token = self._parse_sse_delta(line)
                        if token:
                            if not emitted_any:
                                self._record_served_by(provider)
                            emitted_any = True
                            yield token
                    if emitted_any:
                        return
                    failover_reason = "empty_stream"
                    errors.append(f"{provider.name} stream returned no tokens")
            except httpx.TransportError as exc:
                failover_reason = "transport_error"
                err_msg = f"{provider.name} stream transport error: {type(exc).__name__}"
                log.warning(err_msg)
                errors.append(err_msg)
                if emitted_any:
                    # Do not silently splice two different model outputs mid-response
                    raise LLMError(f"Stream interrupted after partial output: {err_msg}") from exc
            self._record_failover_if_next(idx, failover_reason)

        detail = "; ".join(errors) or "unknown error"
        if saw_rate_limit:
            raise LLMRateLimitError(f"All cloud LLM providers rate-limited or failed: {detail}")
        raise LLMError(f"All cloud LLM providers failed during streaming: {detail}")
