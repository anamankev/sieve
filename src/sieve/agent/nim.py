"""Minimal client for NVIDIA-hosted NIM chat models (OpenAI-compatible API).

Endpoint and request shape: https://docs.api.nvidia.com/nim/reference/llm-apis (accessed
2026-12-11). The key comes from NVIDIA_API_KEY and is never logged.
"""

from __future__ import annotations

import asyncio
import os
import re
import time

import httpx

BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"  # the blueprint's default model
TIMEOUT_S = 120.0
MAX_RETRIES = 10  # free tiers return 429/503 under load and sometimes stall; back off and retry
BACKOFF_S = 5.0
BACKOFF_CAP_S = 300.0
GOOGLE_MIN_GAP_S = 15.0  # pace the Google free tier: at most one request every 15 s
MAX_TOKENS = 4000  # five formulas with hypotheses need well under 2,000


THOUGHT = re.compile(r"<thought>.*?(</thought>|$)", re.S)


def strip_thoughts(text: str) -> str:
    """Drop the <thought> block Gemma 4 writes before its answer (an unclosed one runs to the
    end), so reasoning text can never be read as the answer."""
    return THOUGHT.sub("", text).strip()


GOOGLE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GOOGLE_PREFIX = "gemini/"  # models served by Google AI Studio's OpenAI-compatible endpoint


class NimClient:
    """Chat client for NVIDIA NIM models and, with a `gemini/` prefix, Google AI Studio ones
    (decision 28's Gemma arms); both speak the OpenAI chat-completions shape."""

    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.8) -> None:
        self.google = model.startswith(GOOGLE_PREFIX)
        if self.google:
            key = os.environ.get("GEMINI_API_KEY", "")
            if not key:
                raise RuntimeError("set GEMINI_API_KEY (a Google AI Studio key)")
        else:
            key = os.environ.get("NVIDIA_API_KEY", "")
            if not key.startswith("nvapi-"):
                raise RuntimeError("set NVIDIA_API_KEY (an nvapi- key from build.nvidia.com)")
        self._headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
        self.model = model
        self.temperature = temperature

    def body(self, system: str, user: str) -> dict[str, object]:
        if self.google:
            # Gemma on the Gemini API takes no system role: the instructions lead the turn.
            return {
                "model": self.model.removeprefix(GOOGLE_PREFIX),
                "messages": [{"role": "user", "content": f"{system}\n\n{user}"}],
                "temperature": self.temperature,
                "max_tokens": MAX_TOKENS,
                # Thinking off, as for Nemotron: with it on, Gemma 4 can spend the whole
                # budget in a <thought> block and return no answer (finish_reason "length").
                "reasoning_effort": "none",
            }
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": MAX_TOKENS,
            # Nemotron 3.x reasoning switch (the blueprint's configs pass the same flag);
            # with thinking on, the reply can spend its whole budget before the JSON.
            "chat_template_kwargs": {"enable_thinking": False},
        }

    _last_call = 0.0

    async def _pace(self) -> None:
        gap = GOOGLE_MIN_GAP_S if self.google else 0.0
        wait = NimClient._last_call + gap - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        NimClient._last_call = time.monotonic()

    async def __call__(self, system: str, user: str) -> str:
        body = self.body(system, user)
        base = GOOGLE_URL if self.google else BASE_URL
        async with httpx.AsyncClient(base_url=base, timeout=TIMEOUT_S) as client:
            for attempt in range(MAX_RETRIES):
                last = attempt == MAX_RETRIES - 1
                wait = min(BACKOFF_S * 2**attempt, BACKOFF_CAP_S)
                await self._pace()
                try:
                    r = await client.post("/chat/completions", json=body, headers=self._headers)
                except httpx.TransportError:
                    if last:
                        raise
                    await asyncio.sleep(wait)
                    continue
                if r.status_code in (429, 500, 502, 503, 504) and not last:
                    await asyncio.sleep(wait)
                    continue
                r.raise_for_status()
                msg = r.json()["choices"][0]["message"]
                return strip_thoughts(str(msg.get("content") or msg.get("reasoning_content") or ""))
        raise RuntimeError("unreachable")  # pragma: no cover
