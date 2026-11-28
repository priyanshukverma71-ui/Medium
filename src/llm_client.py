"""Unified .env-driven LLM client for Stage 3 buyers and optional paraphrase layer.

Supports: openai_compatible | gemini | rezolve | ollama.
API keys are loaded strictly from environment/.env and never logged or serialized.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable

from dotenv import load_dotenv


SUPPORTED_PROVIDERS = ("openai_compatible", "gemini", "rezolve", "ollama")


DEFAULT_CHEAP_MODELS: dict[str, str] = {
    "openai_compatible": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
    "rezolve": "gpt-4o-mini",
    "ollama": "llama3.2:3b",
}


@dataclass(frozen=True)
class LLMConfig:
    """Validated provider configuration (redacts API key from repr)."""

    enabled: bool
    provider: str
    model: str
    api_key: str
    base_url: str

    def __repr__(self) -> str:
        return (
            f"LLMConfig(enabled={self.enabled!r}, provider={self.provider!r}, "
            f"model={self.model!r}, api_key={'***' if self.api_key else ''!r}, "
            f"base_url={self.base_url!r})"
        )

    @classmethod
    def from_env(cls, env_path: str | None = None) -> "LLMConfig":
        load_dotenv(dotenv_path=env_path, override=False)
        enabled = os.getenv("LLM_ENABLED", "false").strip().lower() == "true"
        provider = os.getenv("LLM_PROVIDER", "openai_compatible").strip().lower()
        model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_CHEAP_MODELS.get(provider, "")
        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "").strip()
        return cls(
            enabled=enabled,
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )

    def is_ready(self) -> bool:
        if self.provider == "ollama":
            return bool(self.model)
        return bool(self.model and self.api_key)


@dataclass(frozen=True)
class LLMResponse:
    """Normalized LLM generation output with token & latency accounting."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_cost_usd: float


def estimate_cost_usd(
    model: str, prompt_tokens: int, completion_tokens: int
) -> float:
    """Rough conservative USD token cost estimate for budget reporting."""
    m = model.lower()
    if "ollama" in m or m.startswith("llama") or m.startswith("qwen"):
        return 0.0
    if "flash" in m or "mini" in m or "nano" in m:
        in_rate, out_rate = 0.15 / 1_000_000, 0.60 / 1_000_000
    else:
        in_rate, out_rate = 1.25 / 1_000_000, 5.00 / 1_000_000
    return round(prompt_tokens * in_rate + completion_tokens * out_rate, 6)


class LLMClient:
    """Thin provider-agnostic wrapper for chat/JSON generation."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig.from_env()
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self.config.provider not in SUPPORTED_PROVIDERS:
            raise ValueError(f"Unsupported LLM_PROVIDER: {self.config.provider}")
        if not self.config.is_ready():
            raise RuntimeError(
                f"LLM provider '{self.config.provider}' is missing LLM_MODEL or LLM_API_KEY in .env."
            )

        if self.config.provider == "gemini":
            from google import genai

            self._client = genai.Client(api_key=self.config.api_key)
        else:
            import openai

            base_url = self.config.base_url or None
            api_key = self.config.api_key
            if self.config.provider == "ollama":
                base_url = base_url or "http://localhost:11434/v1"
                api_key = api_key or "ollama"
            elif self.config.provider == "rezolve" and not base_url:
                raise RuntimeError(
                    "LLM_PROVIDER=rezolve requires LLM_BASE_URL in .env."
                )
            self._client = openai.OpenAI(api_key=api_key, base_url=base_url)
        return self._client

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        seed: int | None = None,
        json_mode: bool = False,
        max_tokens: int = 320,
    ) -> LLMResponse:
        """Execute one chat completion using configured provider."""
        client = self._ensure_client()
        t0 = time.perf_counter()

        if self.config.provider == "gemini":
            from google.genai import types

            cfg_kwargs: dict[str, Any] = {
                "system_instruction": system_prompt,
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            }
            if json_mode:
                cfg_kwargs["response_mime_type"] = "application/json"
            if seed is not None:
                cfg_kwargs["seed"] = seed
            resp = client.models.generate_content(
                model=self.config.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            text = resp.text or ""
            usage = getattr(resp, "usage_metadata", None)
            p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            c_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        else:
            req: dict[str, Any] = {
                "model": self.config.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode:
                req["response_format"] = {"type": "json_object"}
            if seed is not None:
                req["seed"] = seed
            resp = client.chat.completions.create(**req)
            text = (resp.choices[0].message.content or "") if resp.choices else ""
            usage = getattr(resp, "usage", None)
            p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_tok = int(getattr(usage, "completion_tokens", 0) or 0)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return LLMResponse(
            text=text.strip(),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_cost_usd(self.config.model, p_tok, c_tok),
        )


def make_paraphrase_fn(
    client: LLMClient, *, temperature: float = 0.35
) -> Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]:
    """Create a tone-only paraphrase callback gated by Seller's verifier.

    Returns dict with 'text', 'prompt_tokens', 'completion_tokens', 'latency_ms', 'cost_usd'
    so Seller and Stage 3 evaluators can log exact fallback rates and costs.
    """

    def paraphrase(reply: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        items = context.get("items") or []
        verified_summary = "; ".join(
            f"{it['qty']}x {it['sku']} @ ₹{it['unit_price']}" for it in items
        )
        system_prompt = (
            "You rewrite store negotiation messages to sound natural and courteous. "
            "STRICT RULES: Keep every number, rupee amount, item quantity, and stock figure "
            "100% identical to the draft. NEVER add discounts, fees, taxes, urgency, "
            "scarcity ('limited stock', 'hurry', 'today only'), or extra numbers. "
            "Output ONLY the rewritten single-sentence or two-sentence reply text."
        )
        user_prompt = (
            f"Action: {reply.get('type')}\n"
            f"Verified items: {verified_summary}\n"
            f"Original verified draft: {reply.get('text')}\n"
            "Rewrite politely while keeping all numbers and stock claims exact:"
        )
        resp = client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens=140,
        )
        return {
            "text": resp.text,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "latency_ms": resp.latency_ms,
            "cost_usd": resp.estimated_cost_usd,
        }

    return paraphrase
