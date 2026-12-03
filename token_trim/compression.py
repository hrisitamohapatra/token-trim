"""Model-based compression with Microsoft's LLMLingua-2 (optional).

Install with ``pip install -r requirements-llmlingua.txt``. The first run downloads
the model from Hugging Face (Base ≈ 700 MB, Large ≈ 2 GB); after that it works offline. A GPU helps but CPU
works for normal prompt sizes.

LLMLingua-2 scores every token by how much information it carries and keeps the
top fraction (``rate``). Code blocks are passed through untouched, the same as the
rule-based steps.
"""
from __future__ import annotations

from functools import lru_cache

from .strategies import prose

DEFAULT_MODEL = "microsoft/llmlingua-2-xlm-roberta-large-meetingbank"
SMALL_MODEL = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"


def available() -> bool:
    try:
        import llmlingua  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=2)
def _compressor(model_name: str, device: str):
    from llmlingua import PromptCompressor

    return PromptCompressor(model_name=model_name, use_llmlingua2=True, device_map=device)


def llmlingua_compress(text: str, rate: float = 0.6, model_name: str = SMALL_MODEL, device: str = "cpu") -> str:
    """Keep roughly ``rate`` of the prose tokens (0.6 → drop ~40%)."""
    comp = _compressor(model_name, device)

    def fn(chunk: str) -> str:
        if len(chunk.strip()) < 20:
            return chunk
        res = comp.compress_prompt(chunk, rate=rate, force_tokens=["\n", "?", "."], drop_consecutive=True)
        out = res["compressed_prompt"]
        # keep the surrounding newlines so code fences stay on their own lines
        lead = chunk[: len(chunk) - len(chunk.lstrip())]
        tail = chunk[len(chunk.rstrip()) :]
        return lead + out.strip() + tail

    return prose(text, fn)
