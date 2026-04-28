# pdf2md

CLI that converts a PDF to Markdown using a vision LLM. Two backends:

- **vision** (default) — rasterize each page, send the image to a vision model, get markdown back, then run a document-wide cleanup pass.
- **marker** — run [Marker](https://github.com/VikParuchuri/marker) for OCR/layout, then send extracted figures to a vision model for captions.

## Install

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv tool install --editable .
```

This puts `pdf2md` on your `PATH`.

## Configure

Copy `.env.example` to `.env` and fill in an API key for whichever provider you want to use:

```bash
cp .env.example .env
```

`.env` is loaded from the current working directory (walking up) and then `~/.env`, so a single key in your home dir works from anywhere.

Supported providers:

| Provider     | Env var               |
| ------------ | --------------------- |
| `openrouter` | `OPENROUTER_API_KEY`  |
| `anthropic`  | `ANTHROPIC_API_KEY`   |
| `openai`     | `OPENAI_API_KEY`      |

## Quick start

```bash
# Default: vision backend with cleanup pass
pdf2md convert paper.pdf

# Faster / cheaper — skip the cleanup pass
pdf2md convert paper.pdf --fast

# Raw extraction, no post-processing (debugging)
pdf2md convert paper.pdf --raw

# Different model
pdf2md convert paper.pdf --llm-model google/gemini-2.5-flash

# Marker backend (OCR + figure captions)
pdf2md convert paper.pdf --backend marker
```

Output is written to `./output/` by default. Use `-o <dir>` to override.

The bare `pdf2md <file>` form is also accepted as a shortcut for `pdf2md convert <file>`.

## Persistent defaults

Per-machine defaults live in `~/.pdf2md.json`. Initialize one with:

```bash
pdf2md config init
pdf2md config show
pdf2md config path
```

Precedence: **CLI flag > env var > `~/.pdf2md.json` > built-in default**.

See [`docs/configuration.md`](docs/configuration.md) for the full list of keys.

## Backends — when to pick which

- **vision** — best for documents where layout matters (papers, slide decks, scans). Sends the rendered page image, so it handles tables, equations, and figures well. Costs scale with page count.
- **marker** — best for clean digital PDFs where OCR + layout extraction is enough and you only want vision for figure captions. Cheaper on long documents.

## Development

```bash
uv sync
uv run pytest
```

Source layout:

- `src/pdf2md/cli.py` — Click entrypoint.
- `src/pdf2md/vision_first.py` — vision backend.
- `src/pdf2md/pipeline.py` — marker backend.
- `src/pdf2md/providers/` — provider adapters.
