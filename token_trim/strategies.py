"""Prompt reduction strategies.

Each strategy is a small, pure function ``str -> str``. They run in order, and the
pipeline records how many tokens each one saved. Text inside fenced code blocks
(```...```) and inline code (`...`) is never touched by the prose rewrites, so data
and code in a prompt stay exactly as written.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

# --------------------------------------------------------------------------- helpers

_CODE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")


def prose(text: str, fn: Callable[[str], str]) -> str:
    """Apply ``fn`` only to the parts of ``text`` that are not code."""
    parts = _CODE.split(text)
    return "".join(p if i % 2 else fn(p) for i, p in enumerate(parts))


def fix_case(text: str) -> str:
    """Capitalise the first letter of sentences and list items after words were removed."""
    return re.sub(
        r"(^[ \t]*(?:[-*][ \t]+)?|[.!?]\s+)([a-z])",
        lambda m: m.group(1) + m.group(2).upper(),
        text,
        flags=re.M,
    )


def tidy(text: str) -> str:
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r" +([,.;:!?])", r"\1", text)
    return re.sub(r"^[ \t]*[,;]\s*", "", text, flags=re.M)


# --------------------------------------------------------------------------- rule tables

FILLER = [
    (r"\b(?:hi|hello|hey)(?: there)?[,!.]?\s+", ""),
    (r"\bi hope (?:you are|you're) (?:doing )?well[.!]?\s*", ""),
    (r"\bas an ai(?: language model)?,?\s*", ""),
    (r"\b(?:could|can|would) you (?:please |kindly )?([^?\n]*)\?", r"\1."),  # question → instruction
    (r"\b(?:could|can|would) you (?:please |kindly )?", ""),
    (r"\bi would (?:really )?like you to\s+", ""),
    (r"\bi want you to\s+", ""),
    (r"\bi need you to\s+", ""),
    (r"\bplease (?:make sure to|be sure to|ensure that you)\s+", ""),
    (r"\b(?:make sure to|be sure to)\s+", ""),
    (r"\bit is (?:very |really )?important to note that\s+", ""),
    (r"\bplease note that\s+", ""),
    (r"\bplease\s+", ""),
    (r"\bkindly\s+", ""),
    (r"\b(?:basically|actually|really|literally|simply|just|very|quite)\s+", ""),
    (r"\b(?:thank you|thanks)(?: so much| very much| a lot)?(?: in advance)?(?: for (?:your help|helping[^.!\n]*))?[,.!]*\s*", ""),
    (r"\bi (?:really )?appreciate (?:it|your help|this)[.!]*\s*", ""),
    (r"\bif (?:that's|that is) (?:okay|ok|alright|possible)[,.]?\s*", ""),
]
FILLER = [(re.compile(p, re.I), r) for p, r in FILLER]

SHORTER = [
    (r"\bdue to the fact that\b", "because"),
    (r"\bin order to\b", "to"),
    (r"\bat this point in time\b", "now"),
    (r"\bin the event that\b", "if"),
    (r"\ba (?:large|great) number of (?=(?:our|the|these|those|your|their|my|his|her|its)\b)", "many of "),
    (r"\ba (?:large|great) number of\b", "many"),
    (r"\bwith (?:respect|regard) to\b", "re"),
    (r"\bprior to\b", "before"),
    (r"\bin addition(?: to that)?,?", "also"),
    (r"\bfor example\b", "e.g."),
    (r"\bfor instance\b", "e.g."),
    (r"\bthat is to say\b", "i.e."),
    (r"\band so on\b\.?", "etc."),
    (r"\bapproximately\b", "~"),
    (r"\butili[sz]e\b", "use"),
    (r"\bin spite of the fact that\b", "although"),
    (r"\bhas the ability to\b", "can"),
    (r"\bis able to\b", "can"),
    (r"\bas well as\b", "and"),
    (r"\ba majority of\b", "most"),
    (r"\bon a daily basis\b", "daily"),
]
SHORTER = [(re.compile(p, re.I), r) for p, r in SHORTER]

STOPWORDS = set(
    "a an the is are was were be been being of to in on at by for with that this "
    "these those it its as and or so very".split()
)

# --------------------------------------------------------------------------- strategies


def remove_comments(t: str) -> str:
    return re.sub(r"<!--[\s\S]*?-->", "", t)


def strip_tags(t: str) -> str:
    return re.sub(r"</?[a-zA-Z][^>]*>", "", t)


def _minify_segment(seg: str) -> str | None:
    try:
        return json.dumps(json.loads(seg), separators=(",", ":"), ensure_ascii=False)
    except (ValueError, TypeError):
        return None


def minify_json(t: str) -> str:
    # 1. fenced ```json blocks
    def fence(m: re.Match) -> str:
        out = _minify_segment(m.group(1))
        return m.group(0) if out is None else "```json\n" + out + "\n```"

    t = re.sub(r"```json\s*\n([\s\S]*?)```", fence, t)

    # 2. the whole prompt is JSON
    s = t.strip()
    if s[:1] in "{[":
        out = _minify_segment(s)
        if out is not None:
            return out

    # 3. multi-line JSON objects/arrays embedded in prose
    out, i, n = [], 0, len(t)
    while i < n:
        c = t[i]
        if c in "{[" and (i == 0 or t[i - 1] in " \t\r\n:=("):
            depth, in_str, esc, j = 0, False, False, i
            while j < n:
                x = t[j]
                if in_str:
                    if esc:
                        esc = False
                    elif x == "\\":
                        esc = True
                    elif x == '"':
                        in_str = False
                elif x == '"':
                    in_str = True
                elif x in "{[":
                    depth += 1
                elif x in "}]":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            if depth == 0 and j < n:
                seg = t[i : j + 1]
                if "\n" in seg:
                    mini = _minify_segment(seg)
                    if mini is not None:
                        out.append(mini)
                        i = j + 1
                        continue
        out.append(c)
        i += 1
    return "".join(out)


def strip_markdown(t: str) -> str:
    def fn(x: str) -> str:
        x = re.sub(r"(\*\*|__)(.+?)\1", r"\2", x)
        x = re.sub(r"(^|[^*\w])\*(?!\s)([^*\n]+?)\*(?!\w)", r"\1\2", x)
        x = re.sub(r"^#{1,6}\s+", "", x, flags=re.M)
        return re.sub(r"^\s*([-*_])\1{2,}\s*$", "", x, flags=re.M)

    return prose(t, fn)


def cut_filler(t: str) -> str:
    def fn(x: str) -> str:
        for pat, rep in FILLER:
            x = pat.sub(rep, x)
        return fix_case(tidy(x))

    return prose(t, fn)


def shorten_phrases(t: str) -> str:
    def fn(x: str) -> str:
        for pat, rep in SHORTER:
            x = pat.sub(rep, x)
        return fix_case(tidy(x))

    return prose(t, fn)


def dedupe_lines(t: str) -> str:
    seen, keep = set(), []
    for line in t.split("\n"):
        key = line.strip().lower()
        if key and key != "```":
            if key in seen:
                continue
            seen.add(key)
        keep.append(line)
    return "\n".join(keep)


def collapse_whitespace(t: str) -> str:
    t = t.replace("\r", "")
    t = re.sub(r"[ \t]+$", "", t, flags=re.M)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def drop_stopwords(t: str) -> str:
    def fn(x: str) -> str:
        lines = [
            re.sub(r"\b[A-Za-z]+\b\s*", lambda m: "" if m.group(0).strip().lower() in STOPWORDS else m.group(0), l)
            for l in x.split("\n")
        ]
        return re.sub(r"[ \t]{2,}", " ", "\n".join(lines))

    return prose(t, fn)


# --------------------------------------------------------------------------- registry


@dataclass
class Strategy:
    id: str
    name: str
    desc: str
    run: Callable[[str], str]
    on: bool = True
    lossy: bool = False


STRATEGIES: list[Strategy] = [
    Strategy("comments", "Remove HTML comments", "Drops <!-- … --> notes the model doesn't need.", remove_comments),
    Strategy("tags", "Strip HTML tags", "Removes <div>, <span> and the like. Off by default: XML tags in prompts often matter.", strip_tags, on=False, lossy=True),
    Strategy("json", "Minify JSON", "Rewrites pretty-printed JSON on one line.", minify_json),
    Strategy("md", "Strip markdown styling", "Removes bold/italic markers, heading hashes and divider lines.", strip_markdown),
    Strategy("filler", "Cut filler phrases", 'Drops padding such as "could you please", "basically", "thanks in advance".', cut_filler),
    Strategy("short", "Shorten wordy phrases", '"in order to" → "to", "due to the fact that" → "because".', shorten_phrases),
    Strategy("dupes", "Remove duplicate lines", "Keeps the first copy of any repeated line.", dedupe_lines),
    Strategy("space", "Collapse whitespace", "Trims trailing spaces and squeezes blank lines.", collapse_whitespace),
    Strategy("stop", "Drop stopwords", 'Removes "the", "a", "is", "of"… Terse output, so check it.', drop_stopwords, on=False, lossy=True),
]

BY_ID = {s.id: s for s in STRATEGIES}
DEFAULT_ON = [s.id for s in STRATEGIES if s.on]


# --------------------------------------------------------------------------- pipeline


@dataclass
class StepResult:
    id: str
    name: str
    saved: int


@dataclass
class TrimResult:
    original: str
    trimmed: str
    before: int
    after: int
    steps: list[StepResult] = field(default_factory=list)

    @property
    def saved(self) -> int:
        return self.before - self.after

    @property
    def pct(self) -> float:
        return 100 * self.saved / self.before if self.before else 0.0


def trim(
    text: str,
    count: Callable[[str], int],
    enabled: list[str] | None = None,
    extra: list[tuple[str, str, Callable[[str], str]]] | None = None,
) -> TrimResult:
    """Run the enabled strategies in order, then any ``extra`` steps (id, name, fn).

    ``count`` is any token counter, for example ``Counter('o200k_base').count``.
    """
    enabled = DEFAULT_ON if enabled is None else enabled
    steps = [(s.id, s.name, s.run) for s in STRATEGIES if s.id in enabled] + list(extra or [])
    before = prev = count(text)
    out, results = text, []
    for sid, name, fn in steps:
        out = fn(out)
        c = count(out)
        results.append(StepResult(sid, name, prev - c))
        prev = c
    return TrimResult(text, out, before, prev, results)
