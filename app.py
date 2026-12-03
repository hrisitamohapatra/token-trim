"""Token Trim — Streamlit app.  Run:  streamlit run app.py"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

import streamlit as st

from token_trim import ENCODINGS, STRATEGIES, Counter, claude_count, trim
from token_trim import compression, quality

YELLOW, AZURE, BROWN = "#FEF0B6", "#BBD3E0", "#472F26"
SAMPLE = (Path(__file__).parent / "samples" / "sample_prompt.txt").read_text(encoding="utf-8")

st.set_page_config(page_title="Token Trim", page_icon="✂️", layout="wide")

st.markdown(
    f"""<style>
.block-container{{padding-top:1.6rem;max-width:1240px}}
.hero{{background:{BROWN};color:{YELLOW};border-radius:16px;padding:26px 28px 22px;margin-bottom:22px}}
.hero h1{{font-size:clamp(32px,4vw,46px);line-height:1.05;margin:0 0 4px;color:{YELLOW};font-weight:800;letter-spacing:-.01em}}
.hero p{{margin:0 0 18px;color:{AZURE};max-width:62ch}}
.stats{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}}
.stat{{background:{AZURE};color:{BROWN};border-radius:12px;padding:12px 16px}}
.stat b{{display:block;font-size:clamp(24px,3vw,36px);line-height:1.1;font-variant-numeric:tabular-nums;white-space:nowrap}}
.stat span{{font-size:14px}}
.stat.hot{{background:{YELLOW};color:{BROWN}}}
@media(max-width:700px){{.stats{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
.tv{{font:14px/1.95 ui-monospace,Menlo,monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#fffbea;color:{BROWN};border:1px solid #ecd98f;border-radius:10px;padding:16px;max-height:440px;overflow:auto}}
.tv span{{border-radius:3px}}
.t0{{background:#bbd3e0}}.t1{{background:#e8d2c2}}.t2{{background:#f6dc8a}}.t3{{background:#dce9f0}}.t4{{background:#d7c0b3}}
.lossy{{font-size:12px;color:{YELLOW};background:{BROWN};border-radius:4px;padding:1px 6px;margin-left:6px}}
</style>""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading tokenizer…")
def get_counter(name: str) -> Counter:
    return Counter(name)


def money(v: float) -> str:
    if v == 0:
        return "$0"
    return f"${v:.2g}" if v < 0.01 else f"${v:,.2f}"


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    enc_name = st.selectbox("Tokenizer", list(ENCODINGS), format_func=ENCODINGS.get)
    counter = get_counter(enc_name)
    if enc_name != "estimate" and not counter.exact:
        st.warning("Couldn't load tiktoken's encoding (offline?). Showing an estimate instead.")

    st.subheader("Reduction steps")
    enabled = [s.id for s in STRATEGIES if st.toggle(s.name + (" · lossy" if s.lossy else ""), value=s.on, help=s.desc, key="on_" + s.id)]

    st.subheader("LLMLingua-2")
    extra = []
    if compression.available():
        use_ll = st.toggle("Compress with LLMLingua-2", value=False, help="Model-based compression. Runs after the rule-based steps.")
        if use_ll:
            rate = st.slider("Keep this share of tokens", 0.3, 0.9, 0.6, 0.05)
            model_name = st.selectbox("Model", [compression.SMALL_MODEL, compression.DEFAULT_MODEL], format_func=lambda m: "Base (faster)" if m == compression.SMALL_MODEL else "Large (better)")
            extra.append(("llmlingua", "LLMLingua-2", lambda t: compression.llmlingua_compress(t, rate=rate, model_name=model_name)))
    else:
        st.caption("Not installed. Add it with  \n`pip install -r requirements-llmlingua.txt`")

    st.subheader("Cost")
    price = st.number_input("Input price, USD per 1M tokens", min_value=0.0, value=3.0, step=0.25, help="$3 is an example. Use your model's current price.")
    calls = st.number_input("Calls per day", min_value=0, value=1000, step=100)

# ----------------------------------------------------------------------------- run
if "inp" not in st.session_state:
    st.session_state.inp = SAMPLE

with st.spinner("Trimming…"):
    try:
        res = trim(st.session_state.inp, counter.count, enabled, extra)
    except Exception as err:  # LLMLingua download/run failures shouldn't kill the app
        st.error(f"A step failed: {err}. Showing the result without LLMLingua.")
        res = trim(st.session_state.inp, counter.count, enabled)

approx = "" if counter.exact else "~"
monthly = res.saved * price / 1e6 * calls * 30

st.markdown(
    f"""<div class="hero"><h1>Token Trim</h1>
<p>Count the tokens in a prompt, cut what the model doesn't need, and check the answer didn't change.</p>
<div class="stats">
<div class="stat"><b>{approx}{res.before:,}</b><span>tokens before</span></div>
<div class="stat"><b>{approx}{res.after:,}</b><span>tokens after</span></div>
<div class="stat hot"><b>{res.pct:.0f}%</b><span>{res.saved:,} tokens saved</span></div>
<div class="stat"><b>{money(monthly)}</b><span>saved per month</span></div>
</div></div>""",
    unsafe_allow_html=True,
)

left, right = st.columns(2, gap="medium")
with left:
    st.subheader("Your prompt")
    st.text_area("Prompt", key="inp", height=380, label_visibility="collapsed")
    b1, b2, _ = st.columns([1, 1, 3])
    b1.button("Sample", on_click=lambda: st.session_state.update(inp=SAMPLE), width="stretch")
    b2.button("Clear", on_click=lambda: st.session_state.update(inp=""), width="stretch")
    st.caption(f"{len(res.original):,} chars · {len(res.original.split()):,} words · {approx}{res.before:,} tokens")
with right:
    st.subheader("Trimmed prompt")
    st.code(res.trimmed or " ", language=None, wrap_lines=True, height=380)
    st.caption(f"{len(res.trimmed):,} chars · {len(res.trimmed.split()):,} words · {approx}{res.after:,} tokens · copy with the icon in the corner")

st.subheader("Tokens saved by each step")
rows = [{"Step": s.name, "Tokens saved": s.saved, "Share": (s.saved / res.saved if res.saved > 0 else 0.0)} for s in res.steps]
st.dataframe(
    rows,
    hide_index=True,
    width="stretch",
    column_config={"Share": st.column_config.ProgressColumn("Share of saving", min_value=0.0, max_value=1.0, format="percent")},
)

tab_q, tab_tv, tab_c, tab_dl = st.tabs(["Quality check", "Token view", "Exact Claude count", "Download"])

# ----------------------------------------------------------------------------- quality
with tab_q:
    st.markdown("Send **both** prompts to the same model and compare the answers. A big token saving only counts if the answer stays the same.")
    c1, c2, c3 = st.columns([1, 1.4, 1.4])
    provider = c1.selectbox("Provider", ["anthropic", "openai"], format_func={"anthropic": "Anthropic (Claude)", "openai": "OpenAI"}.get)
    model = c2.text_input("Model", value=quality.DEFAULT_MODELS[provider], key="model_" + provider, help="Model names change often. Use the one you actually call.")
    env_key = "ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY"
    key = c3.text_input("API key", type="password", value="", placeholder=f"or set {env_key}", help="Used only for this request. Never stored.")
    use_judge = st.checkbox("Also ask the model to grade the two answers (one extra call)", value=True)
    if st.button("Run quality check", type="primary"):
        if not (key or os.environ.get(env_key)):
            st.error(f"Add an API key above or set {env_key}.")
        else:
            with st.spinner("Asking the model twice…"):
                try:
                    st.session_state.report = quality.check(res.original, res.trimmed, provider, model, api_key=key or None, use_judge=use_judge)
                except Exception as err:
                    st.session_state.report = None
                    st.error(f"Request failed: {err}")
    rep = st.session_state.get("report")
    if rep:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Word overlap", f"{rep.overlap:.0f}%")
        if rep.judge:
            m2.metric("Judge score", f"{rep.judge.get('score', 0)}/10", rep.judge.get("verdict") or None, delta_color="off")
        m3.metric("Input tokens (API)", f"{rep.trimmed.input_tokens:,}", f"{rep.trimmed.input_tokens - rep.original.input_tokens:,}", delta_color="inverse")
        m4.metric("Output tokens", f"{rep.trimmed.output_tokens:,}", f"{rep.trimmed.output_tokens - rep.original.output_tokens:,}", delta_color="off")
        if rep.judge and rep.judge.get("reason"):
            st.info(rep.judge["reason"])
        a, b = st.columns(2)
        a.markdown("**Answer to the original**")
        a.write(rep.original.text)
        b.markdown("**Answer to the trimmed prompt**")
        b.write(rep.trimmed.text)

# ----------------------------------------------------------------------------- token view
with tab_tv:
    which = st.radio("Show", ["Trimmed", "Original"], horizontal=True, label_visibility="collapsed")
    text = res.trimmed if which == "Trimmed" else res.original
    toks = counter.tokens(text)
    if not counter.exact:
        st.caption("The token view needs an exact tokenizer. Pick a GPT tokenizer in the sidebar.")
    elif toks:
        cap = 4000
        spans = "".join(f'<span class="t{i % 5}">{html.escape(t)}</span>' for i, t in enumerate(toks[:cap]))
        st.markdown(f'<div class="tv">{spans}</div>', unsafe_allow_html=True)
        if len(toks) > cap:
            st.caption(f"Showing the first {cap:,} of {len(toks):,} tokens.")

# ----------------------------------------------------------------------------- claude count
with tab_c:
    st.markdown("Claude uses its own tokenizer, so the GPT counts above are only close. This asks Anthropic's token-counting endpoint for the exact number (free, needs a key).")
    k1, k2 = st.columns(2)
    cmodel = k1.text_input("Claude model", value=quality.DEFAULT_MODELS["anthropic"], key="cmodel")
    ckey = k2.text_input("Anthropic API key", type="password", placeholder="or set ANTHROPIC_API_KEY", key="ckey")
    if st.button("Count with Claude"):
        try:
            before = claude_count(res.original, cmodel, ckey or None)
            after = claude_count(res.trimmed, cmodel, ckey or None)
            x1, x2, x3 = st.columns(3)
            x1.metric("Before", f"{before:,}")
            x2.metric("After", f"{after:,}")
            x3.metric("Saved", f"{(before - after) / before * 100 if before else 0:.0f}%", f"-{before - after:,} tokens", delta_color="inverse")
        except Exception as err:
            st.error(f"Request failed: {err}")

# ----------------------------------------------------------------------------- download
with tab_dl:
    report = {
        "encoding": enc_name, "exact": counter.exact, "before": res.before, "after": res.after,
        "saved": res.saved, "pct": round(res.pct, 1), "monthly_usd": round(monthly, 2),
        "steps": [s.__dict__ for s in res.steps], "trimmed": res.trimmed,
    }
    d1, d2 = st.columns(2)
    d1.download_button("Trimmed prompt (.txt)", res.trimmed, "trimmed_prompt.txt", width="stretch")
    d2.download_button("Report (.json)", json.dumps(report, indent=2, ensure_ascii=False), "token_trim_report.json", width="stretch")
