from __future__ import annotations

from dataclasses import dataclass

from app.config import (
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
    OPENAI_TIMEOUT_S,
)


@dataclass
class ChatResult:
    status: str  # "ok" | "llm_not_configured" | "llm_error"
    text: str
    model: str | None = None
    error: str | None = None


def is_configured() -> bool:
    return bool(OPENAI_API_KEY)


def chat(system: str, user: str, *, max_tokens: int = 1500, temperature: float = 0.2) -> ChatResult:
    """Synchronous, non-streaming chat completion via OpenAI-compatible API.

    Reads OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL from config.
    Returns a ChatResult; never raises.
    """
    if not is_configured():
        return ChatResult(status="llm_not_configured", text="", model=OPENAI_MODEL)

    try:
        from openai import OpenAI  # type: ignore
    except ImportError as e:
        return ChatResult(status="llm_error", text="", error=f"openai package not installed: {e}")

    try:
        kwargs: dict = {"api_key": OPENAI_API_KEY, "timeout": OPENAI_TIMEOUT_S}
        if OPENAI_BASE_URL:
            kwargs["base_url"] = OPENAI_BASE_URL
        client = OpenAI(**kwargs)
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = (resp.choices[0].message.content or "").strip()
        if not text:
            return ChatResult(status="llm_error", text="", model=OPENAI_MODEL, error="empty completion")
        return ChatResult(status="ok", text=text, model=OPENAI_MODEL)
    except Exception as e:  # noqa: BLE001 — surface any network/SDK error as llm_error
        return ChatResult(status="llm_error", text="", model=OPENAI_MODEL, error=str(e))
