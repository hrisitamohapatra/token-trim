"""Quality check: does the trimmed prompt still get the same answer?

Sends the original and the trimmed prompt to the same model, then compares the
two answers in two ways:

1. **Overlap**: a word-level similarity score (0-100) from ``difflib``. Cheap, no
   extra API call, but it only measures wording.
2. **Judge**: asks a model to grade whether answer B covers what answer A covers
   (1-10, with a one-line reason). Slower but closer to "is it still correct?".

Works with Anthropic (``ANTHROPIC_API_KEY``) or OpenAI (``OPENAI_API_KEY``).
Model names change often, so pass the model you actually use.
"""
from __future__ import annotations

import difflib
import json
import os
import re
from dataclasses import dataclass

DEFAULT_MODELS = {"anthropic": "claude-haiku-5-5", "openai": "gpt-4.1-mini"}

JUDGE_PROMPT = """You are checking whether a shortened prompt changed a model's answer.

TASK (original prompt):
<task>
{task}
</task>

ANSWER A (from the original prompt):
<a>
{a}
</a>

ANSWER B (from the shortened prompt):
<b>
{b}
</b>

Score how well answer B preserves the content, correctness and instructions-following
of answer A, from 1 (lost or wrong) to 10 (equivalent). Wording and order don't matter.
Reply with JSON only: {{"score": <1-10>, "verdict": "equivalent" | "minor loss" | "major loss", "reason": "<one sentence>"}}"""


@dataclass
class Answer:
    text: str
    input_tokens: int
    output_tokens: int


@dataclass
class QualityReport:
    original: Answer
    trimmed: Answer
    overlap: float
    judge: dict | None


def ask(provider: str, model: str, prompt: str, api_key: str | None = None, max_tokens: int = 800) -> Answer:
    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        r = client.messages.create(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}])
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return Answer(text, r.usage.input_tokens, r.usage.output_tokens)
    if provider == "openai":
        import openai

        client = openai.OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        r = client.chat.completions.create(
            model=model, max_completion_tokens=max_tokens, messages=[{"role": "user", "content": prompt}]
        )
        return Answer(r.choices[0].message.content or "", r.usage.prompt_tokens, r.usage.completion_tokens)
    raise ValueError(f"unknown provider: {provider}")


def overlap(a: str, b: str) -> float:
    """Word-level similarity, 0-100."""
    return 100 * difflib.SequenceMatcher(None, a.lower().split(), b.lower().split()).ratio()


def parse_judge(raw: str) -> dict:
    m = re.search(r"\{[\s\S]*\}", raw)
    try:
        data = json.loads(m.group(0))
        data["score"] = int(data.get("score", 0))
        data.setdefault("verdict", "")
        data.setdefault("reason", "")
        return data
    except (AttributeError, ValueError, TypeError):
        return {"score": 0, "verdict": "unparsed", "reason": raw.strip()[:200]}


def check(
    original: str,
    trimmed: str,
    provider: str = "anthropic",
    model: str | None = None,
    judge_model: str | None = None,
    api_key: str | None = None,
    use_judge: bool = True,
) -> QualityReport:
    model = model or DEFAULT_MODELS[provider]
    a = ask(provider, model, original, api_key)
    b = ask(provider, model, trimmed, api_key)
    verdict = None
    if use_judge:
        raw = ask(provider, judge_model or model, JUDGE_PROMPT.format(task=original, a=a.text, b=b.text), api_key, 300)
        verdict = parse_judge(raw.text)
    return QualityReport(a, b, overlap(a.text, b.text), verdict)
