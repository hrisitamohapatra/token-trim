from pathlib import Path

from token_trim import Counter, estimate, trim
from token_trim.quality import overlap, parse_judge
from token_trim.strategies import (
    collapse_whitespace,
    cut_filler,
    dedupe_lines,
    drop_stopwords,
    minify_json,
    remove_comments,
    shorten_phrases,
    strip_markdown,
)

SAMPLE = (Path(__file__).parent.parent / "samples" / "sample_prompt.txt").read_text(encoding="utf-8")


def test_filler_and_case():
    assert cut_filler("Could you please read the file?") == "Read the file."
    assert cut_filler("Hi there! Please be concise.") == "Be concise."
    assert cut_filler("- please make sure to only use the data.") == "- Only use the data."


def test_filler_leaves_code_alone():
    text = 'Please summarise.\n```json\n{"text": "very good, please"}\n```'
    out = cut_filler(text)
    assert '"very good, please"' in out and out.startswith("Summarise.")


def test_shorten():
    assert shorten_phrases("In order to win, utilize tests.") == "To win, use tests."
    assert shorten_phrases("due to the fact that it rains") == "Because it rains"


def test_json_minify_fenced_and_embedded():
    fenced = '```json\n{\n  "a": [1, 2]\n}\n```'
    assert minify_json(fenced) == '```json\n{"a":[1,2]}\n```'
    embedded = 'Data: {\n  "k": "v"\n} end'
    assert minify_json(embedded) == 'Data: {"k":"v"} end'
    broken = 'Data: {\n  "k": \n} end'
    assert minify_json(broken) == broken


def test_markdown_comments_dupes_space():
    assert strip_markdown("### Title\n**bold** and *it*") == "Title\nbold and it"
    assert remove_comments("a <!-- x --> b") == "a  b"
    assert dedupe_lines("x\ny\nx\n\n\n") == "x\ny\n\n\n"
    assert collapse_whitespace("a   b  \n\n\n\nc ") == "a b\n\nc"


def test_stopwords():
    assert drop_stopwords("The cat is on the mat") == "cat mat"


def test_pipeline_with_estimate_counter():
    res = trim(SAMPLE, estimate)
    assert res.after < res.before
    assert sum(s.saved for s in res.steps) == res.saved
    assert "Battery dies very quickly." in res.trimmed  # data untouched


def test_counter_falls_back_or_counts():
    c = Counter("o200k_base")
    n = c.count("Hello world")
    assert n == (2 if c.exact else estimate("Hello world"))
    assert Counter("estimate").count("abcdefgh") == 2


def test_quality_helpers():
    assert overlap("a b c", "a b c") == 100
    assert parse_judge('ok {"score": 8, "verdict": "minor loss", "reason": "x"}')["score"] == 8
    assert parse_judge("nonsense")["verdict"] == "unparsed"


def test_quality_check_flow(monkeypatch):
    from token_trim import quality as q

    calls = []

    def fake_ask(provider, model, prompt, api_key=None, max_tokens=800):
        calls.append(prompt)
        if prompt.startswith("You are checking"):
            return q.Answer('{"score": 9, "verdict": "equivalent", "reason": "Same points."}', 50, 20)
        return q.Answer("Battery and strap complaints.", len(prompt) // 4, 10)

    monkeypatch.setattr(q, "ask", fake_ask)
    rep = q.check("long prompt " * 10, "short prompt", "anthropic")
    assert len(calls) == 3 and rep.overlap == 100 and rep.judge["score"] == 9
    assert rep.trimmed.input_tokens < rep.original.input_tokens


def test_hr_sample_edge_cases():
    assert cut_filler("Hello! Thanks so much for helping me with this, I really appreciate it.\n\nRank them.") == "Rank them."
    assert cut_filler("- If that's okay, also suggest one question.") == "- Also suggest one question."
    assert shorten_phrases("A large number of our reports, and so on.") == "Many of our reports, etc."
