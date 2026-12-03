"""Token counting.

* OpenAI models: exact counts with ``tiktoken`` (runs locally; the encoding file is
  downloaded once on first use and cached).
* Claude: exact counts through Anthropic's token-counting endpoint (needs an API key).
* Anything else: a quick ~4 characters-per-token estimate.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache

ENCODINGS = {
    "o200k_base": "GPT-4o and newer OpenAI models (o200k)",
    "cl100k_base": "GPT-4 / GPT-3.5 (cl100k)",
    "estimate": "Estimate, ~4 chars per token (Claude, Gemini, others)",
}


@lru_cache(maxsize=4)
def _encoding(name: str):
    import tiktoken

    return tiktoken.get_encoding(name)


def estimate(text: str) -> int:
    return math.ceil(len(text) / 4) if text else 0


class Counter:
    """``Counter('o200k_base').count(text)`` → int. Falls back to an estimate if
    tiktoken or the encoding can't be loaded (``.exact`` tells you which)."""

    def __init__(self, encoding: str = "o200k_base"):
        self.name = encoding
        self.enc = None
        if encoding != "estimate":
            try:
                self.enc = _encoding(encoding)
            except Exception as err:  # offline, missing package, etc.
                self.error = str(err)

    @property
    def exact(self) -> bool:
        return self.enc is not None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.enc is None:
            return estimate(text)
        return len(self.enc.encode(text, disallowed_special=()))

    def tokens(self, text: str) -> list[str]:
        """Split text into its tokens as strings (for the token view)."""
        if self.enc is None or not text:
            return []
        out, buf = [], []
        for tid in self.enc.encode(text, disallowed_special=()):
            buf.append(tid)
            piece = self.enc.decode_bytes(buf)
            try:
                out.append(piece.decode("utf-8"))
                buf = []
            except UnicodeDecodeError:
                if len(buf) >= 4:  # give up on a broken sequence
                    out.append(piece.decode("utf-8", errors="replace"))
                    buf = []
        if buf:
            out.append(self.enc.decode_bytes(buf).decode("utf-8", errors="replace"))
        return out


def claude_count(text: str, model: str, api_key: str | None = None) -> int:
    """Exact input-token count for a Claude model, as one user message."""
    import anthropic

    client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
    resp = client.messages.count_tokens(model=model, messages=[{"role": "user", "content": text}])
    return resp.input_tokens
