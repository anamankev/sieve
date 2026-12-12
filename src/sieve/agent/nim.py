"""Minimal client for NVIDIA-hosted NIM chat models (OpenAI-compatible API).

Endpoint and request shape: https://docs.api.nvidia.com/nim/reference/llm-apis (accessed
2026-12-11). The key comes from NVIDIA_API_KEY and is never logged.
"""

from __future__ import annotations

import asyncio
import os

import httpx

BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"  # the blueprint's default model
TIMEOUT_S = 120.0
MAX_RETRIES = 5  # free-tier rate limits return 429; back off and retry
BACKOFF_S = 4.0
MAX_TOKENS = 4000  # five formulas with hypotheses need well under 2,000


class NimClient:
    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = 0.8) -> None:
        key = os.environ.get("NVIDIA_API_KEY", "")
        if not key.startswith("nvapi-"):
            raise RuntimeError("set NVIDIA_API_KEY (an nvapi- key from build.nvidia.com)")
        self._headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
        self.model = model
        self.temperature = temperature

    async def __call__(self, system: str, user: str) -> str:
        body = {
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
        async with httpx.AsyncClient(base_url=BASE_URL, timeout=TIMEOUT_S) as client:
            for attempt in range(MAX_RETRIES):
                r = await client.post("/chat/completions", json=body, headers=self._headers)
                if r.status_code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(BACKOFF_S * 2**attempt)
                    continue
                r.raise_for_status()
                msg = r.json()["choices"][0]["message"]
                return str(msg.get("content") or msg.get("reasoning_content") or "")
        raise RuntimeError("unreachable")  # pragma: no cover
