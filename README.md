# Token Trim

**Count the tokens in an LLM prompt, cut the ones the model doesn't need, and check the answer didn't change.**

A Streamlit app, a Python package and CLI, and a no-install browser version. It counts tokens exactly
with OpenAI's tokenizers (and Claude's through Anthropic's API), runs a chain of reduction steps
that each report what they saved, can add model-based compression with Microsoft's LLMLingua-2, and
turns the saving into dollars per month.

![Token Trim with LLMLingua on: 226 → 93 tokens, 59% saved](docs/screenshots/01-sample-llmlingua-overview.png)

---

## Results

Measured with the GPT-4o tokenizer (`o200k_base`), with LLMLingua-2 Base keeping 60% of tokens, a $3 per 1M
token price and 1,000 calls a day.

| Prompt | Rule-based steps only | Rules + LLMLingua-2 |
|---|---|---|
| `samples/sample_prompt.txt` (feedback summary) | 226 → 125 tokens, **−45%** | 226 → 93 tokens, **−59%** |
| `samples/hr_screening_prompt.txt` (resume ranking) | 493 → 311 tokens, **−37%** | 493 → 243 tokens, **−51%** |

At that volume the HR prompt saves about $16 a month with the rules alone and $22.50 a month with LLMLingua.
The LLMLingua column is from the screenshots below. Model-based compression can vary a little between runs and versions.

### What the numbers show

- **Minifying JSON is the biggest single win** on prompts that carry data: 62 of the 171 tokens saved on
  the HR prompt. Pretty-printed indentation costs real tokens and the model doesn't need it.
- **Filler and leftover notes come next.** Politeness ("could you please", "thanks so much") saved 39
  tokens, and two forgotten HTML comments cost 29 tokens on their own.
- **LLMLingua saves the most but changes the text.** It added a further 79 tokens of saving on the HR
  prompt, but the output becomes telegraphic. In the sample, "Act as a senior data analyst" turns into
  "senior data analyst.", and "don't" turns into `don ' t`. The JSON survives untouched because code
  blocks are protected.

That trade-off is why the app has a **quality check**: a bigger saving only counts if the model's answer
stays the same.

| Rules only: readable output | Rules + LLMLingua: shorter but telegraphic |
|---|---|
| ![HR prompt, rule-based steps](docs/screenshots/03-hr-rules-overview.png) | ![HR prompt with LLMLingua](docs/screenshots/05-hr-llmlingua-overview.png) |

<details>
<summary>Per-step breakdowns and the quality-check panel</summary>

**HR prompt, rule-based steps.** Minify JSON and Cut filler do most of the work.
![Steps table for the HR prompt](docs/screenshots/04-hr-rules-steps.png)

**HR prompt with LLMLingua-2.** It becomes the largest single step (31.6% of the saving).
![Steps table with LLMLingua](docs/screenshots/06-hr-llmlingua-steps.png)

**Sample prompt with LLMLingua-2, quality check set to OpenAI.**
![Sample prompt steps and quality check](docs/screenshots/02-sample-llmlingua-steps.png)

</details>

> The screenshots were taken on v0.2. Since then, a fix to the filler rules takes the HR prompt from
> 322 to 311 tokens with the rules alone, and the leftover "For helping me with this" line is gone.

---

## Features

**Counting**
- Exact counts for OpenAI models with `tiktoken`: `o200k_base` (GPT-4o and newer) and `cl100k_base` (GPT-4, GPT-3.5)
- Exact counts for Claude through Anthropic's free token-counting endpoint (needs an API key)
- A ~4 characters-per-token estimate for any other model
- A token view that colours each token, so you can see where they go

**Reduction steps** run in order, and each one reports the tokens it saved:

| id | Step | Default |
|---|---|---|
| `comments` | Remove HTML comments | on |
| `tags` | Strip HTML tags (lossy: XML tags in prompts often matter) | off |
| `json` | Minify JSON: fenced, embedded or whole-prompt | on |
| `md` | Strip markdown styling | on |
| `filler` | Cut filler ("could you please…?" becomes an instruction, "basically", "thanks in advance") | on |
| `short` | Shorten wordy phrases ("in order to" → "to", "a large number of" → "many") | on |
| `dupes` | Remove duplicate lines | on |
| `space` | Collapse whitespace | on |
| `stop` | Drop stopwords (lossy) | off |
| LLMLingua-2 | Model-based compression with a keep-rate slider (optional install) | off |

Text inside code fences and inline code is never rewritten, so data and code stay exactly as written.

**Quality check.** Sends the original and the trimmed prompt to the same model (Anthropic or OpenAI) and compares the answers two ways:
- *word overlap*: a 0–100 similarity score, with no extra API call
- *judge*: the model grades whether answer B keeps what answer A says (1–10, with a one-line reason)

**Cost.** Saving per call, per day and per month at your price and call volume.

**Downloads.** The trimmed prompt as `.txt` and a full report as `.json`.

---

## How to run it

### 1. Check Python

You need Python 3.10 or newer.

```bash
python --version
```

On Mac or Linux, use `python3` in every command below. On Windows, if `python` isn't found, try `py`.

### 2. Open a terminal in the project folder

```bash
cd path/to/token-trim
```

On Windows, you can type `cmd` into the File Explorer address bar while inside the folder.

### 3. Create and activate a virtual environment

```bash
python -m venv .venv
```

| Windows | Mac / Linux |
|---|---|
| `.venv\Scripts\activate` | `source .venv/bin/activate` |

You'll see `(.venv)` at the start of the line. Activate it again each time you open a new terminal.

### 4. Install the packages

```bash
pip install -r requirements.txt
```

### 5. Start the app

```bash
streamlit run app.py
```

It opens at `http://localhost:8501`. The first run downloads tiktoken's encoding file (a few MB).
To stop the app, press **Ctrl + C** in the terminal. Closing the browser tab doesn't stop it.

### 6. Try it

- Paste a prompt, or click **Sample**. Both files in `samples/` make good tests.
- Switch steps on and off in the sidebar and watch each step's saving in the table.
- **Quality check** tab: choose a provider, paste your API key and run the check.
- **Exact Claude count** tab: the exact token count for Claude.
- **Download** tab: get the trimmed prompt and the report.

### Optional: LLMLingua-2

```bash
pip install -r requirements-llmlingua.txt
```

Restart the app and switch on **Compress with LLMLingua-2**. The first time, it downloads the model from
Hugging Face: about 700 MB for **Base (faster)** and about 2 GB for **Large (better)**. It's then cached in
`~/.cache/huggingface/hub` (on Windows, `C:\Users\<you>\.cache\huggingface\hub`) and works offline.

### API keys

Set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`, or paste a key into the app. Keys are used only for that
request and never saved. Model names change often, so the defaults (`DEFAULT_MODELS` in
`token_trim/quality.py`) can be edited in the app's **Model** box.

| | Windows (PowerShell) | Mac / Linux |
|---|---|---|
| Set a key for this session | `$env:ANTHROPIC_API_KEY="sk-..."` | `export ANTHROPIC_API_KEY="sk-..."` |

---

## Command line

```bash
python -m token_trim samples/sample_prompt.txt            # report to stderr, trimmed prompt to stdout
python -m token_trim prompt.txt -o trimmed.txt --json     # write the trimmed prompt and print a JSON report
python -m token_trim prompt.txt --on json,space,dupes     # choose which steps to run
python -m token_trim prompt.txt --llmlingua 0.6           # add LLMLingua-2, keeping ~60%
python -m token_trim --list                               # list every step
```

## Use it from Python

```python
from token_trim import Counter, trim, quality

counter = Counter("o200k_base")
res = trim(open("prompt.txt", encoding="utf-8").read(), counter.count)
print(res.before, res.after, f"{res.pct:.0f}%")
for step in res.steps:
    print(step.name, step.saved)

report = quality.check(res.original, res.trimmed, provider="anthropic", model="claude-haiku-5-5")
print(report.overlap, report.judge)
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Browser version

Double-click `web/index.html`. It works offline: the tokenizer is bundled in `web/tok/`, so nothing you paste leaves your
browser. It has counting, the rule-based steps, cost and the token view. LLMLingua and the quality check need
Python, so they're only in the Streamlit app.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognised | Use `python3`, or `py` on Windows. On Windows, reinstall Python with **Add Python to PATH** ticked. |
| `streamlit` is not recognised | The virtual environment isn't active. Repeat step 3. |
| `pytest` can't find `token_trim` | Run it from the project folder (`pytest.ini` points it at the package), or use `python -m pytest -q`. |
| Yellow Hugging Face "symlinks" warning on Windows | Harmless: the cache just uses a bit more disk space. To hide it, set `HF_HUB_DISABLE_SYMLINKS_WARNING=1`, or turn on Developer Mode. |
| The app shows "Trimming…" for a long time | LLMLingua is downloading or loading its model, which only takes long the first time. Watch the terminal for progress. |
| The quality check shows a model error | The model name is out of date. Type a current one into the **Model** box. |
| Ctrl + C doesn't stop the app | Press it again, close the terminal, or end **Python** in Task Manager. |

---

## Project structure

```
token-trim/
├── app.py                     Streamlit app
├── token_trim/
│   ├── counting.py            tiktoken, Claude count API, estimate, token view
│   ├── strategies.py          rule-based steps and the pipeline
│   ├── compression.py         LLMLingua-2 (optional)
│   ├── quality.py             answer comparison: overlap and model judge
│   └── __main__.py            command line
├── tests/                     pytest suite (11 tests)
├── samples/                   example prompts
├── web/                       offline browser version
├── docs/screenshots/          screenshots used in this README
├── .streamlit/config.toml     theme
└── requirements*.txt
```

## Next steps

- Run the quality check over a set of prompts and chart token saving against judge score for each step
- Add a "protect" list of words or sections that must never change (for example "Act as…" role lines, which LLMLingua drops)
- Cache API answers so repeat checks are free
- Deploy to Streamlit Community Cloud

## Colours

Light Yellow `#FEF0B6`, Light Azure `#BBD3E0` and Dark Gray Brown `#472F26`. The app theme is in
`.streamlit/config.toml`, and the web page's palette is the `:root` block at the top of `web/index.html`.

## License

MIT. See [LICENSE](LICENSE). The bundled tokenizer files in `web/tok/` come from js-tiktoken and OpenAI's tiktoken (both MIT).
