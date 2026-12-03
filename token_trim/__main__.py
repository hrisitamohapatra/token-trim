"""Command line: ``python -m token_trim prompt.txt``  (or pipe text on stdin)."""
from __future__ import annotations

import argparse
import json
import sys

from . import DEFAULT_ON, ENCODINGS, STRATEGIES, Counter, trim


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="token_trim", description="Count and trim LLM prompt tokens.")
    p.add_argument("file", nargs="?", help="prompt file (default: stdin)")
    p.add_argument("-e", "--encoding", default="o200k_base", choices=list(ENCODINGS))
    p.add_argument("--on", default=",".join(DEFAULT_ON), help="comma-separated step ids to run")
    p.add_argument("--llmlingua", type=float, metavar="RATE", help="also compress with LLMLingua-2, keeping RATE (e.g. 0.6)")
    p.add_argument("--price", type=float, default=3.0, help="USD per 1M input tokens (default 3)")
    p.add_argument("--calls", type=int, default=1000, help="calls per day (default 1000)")
    p.add_argument("-o", "--out", help="write the trimmed prompt here")
    p.add_argument("--json", action="store_true", help="print a JSON report")
    p.add_argument("--list", action="store_true", help="list the steps and exit")
    a = p.parse_args(argv)

    if a.list:
        for s in STRATEGIES:
            print(f"{s.id:9} {'on ' if s.on else 'off'} {'(lossy) ' if s.lossy else ''}{s.name}: {s.desc}")
        return 0

    text = open(a.file, encoding="utf-8").read() if a.file else sys.stdin.read()
    counter = Counter(a.encoding)
    extra = []
    if a.llmlingua:
        from .compression import llmlingua_compress

        extra.append(("llmlingua", "LLMLingua-2", lambda t: llmlingua_compress(t, rate=a.llmlingua)))
    res = trim(text, counter.count, [x.strip() for x in a.on.split(",") if x.strip()], extra)
    monthly = res.saved * a.price / 1e6 * a.calls * 30

    if a.out:
        open(a.out, "w", encoding="utf-8").write(res.trimmed)
    if a.json:
        print(json.dumps({
            "encoding": a.encoding, "exact": counter.exact, "before": res.before, "after": res.after,
            "saved": res.saved, "pct": round(res.pct, 1), "monthly_usd": round(monthly, 2),
            "steps": [s.__dict__ for s in res.steps], "trimmed": res.trimmed,
        }, ensure_ascii=False, indent=2))
        return 0

    approx = "" if counter.exact else "~"
    print(f"Tokens: {approx}{res.before} → {approx}{res.after}  (−{res.saved}, {res.pct:.0f}%)  [{a.encoding}]", file=sys.stderr)
    for s in res.steps:
        print(f"  {s.name:26} −{s.saved}", file=sys.stderr)
    print(f"Saves ${monthly:,.2f}/month at ${a.price}/1M tokens × {a.calls} calls/day", file=sys.stderr)
    if not a.out:
        print(res.trimmed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
