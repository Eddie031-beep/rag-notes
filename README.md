# RAG of your notes

A chatbot that answers from **your own material** (Obsidian vault, notes, PDFs) instead of giving generic answers, with sources for every claim.

**Stack:** Python · LlamaIndex (retrieval) · ChromaDB · Claude Haiku 5.5 via the official `anthropic` SDK · FastEmbed (local, free embeddings)

## How it works

```
INGEST (ingest.py)                         QUERY (chat.py)
vault/*.md *.pdf *.txt                     question
  → loader: frontmatter, tags,               → rewrite follow-ups into standalone query
    [[wikilinks]] cleaned                    → embed query → ChromaDB top-k
  → chunk: Markdown headers → 512 tokens     → drop chunks below MIN_SCORE
  → embed (FastEmbed, multilingual)          → Claude answers ONLY from chunks, cites [n]
  → ChromaDB (persisted on disk)             → sources + obsidian:// links
```

Ingestion is **incremental**: each chunk stores its file's SHA-256. Re-running only re-embeds new or changed files and removes deleted ones. That's how you "keep feeding it".

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/mac: source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env          # then set ANTHROPIC_API_KEY, VAULT_PATH, VAULT_NAME
```

Requires Python 3.10+. The first run downloads the embedding model (~220 MB).

**Windows with Smart App Control:** if it fails with `ImportError: DLL load failed while importing _util_cy` (blocked by an Application Control policy), SQLAlchemy's compiled extension (imported by LlamaIndex) is being blocked. Reinstall it as pure Python inside the venv:

```bash
set DISABLE_SQLALCHEMY_CEXT=1
pip install --force-reinstall --no-deps --no-binary sqlalchemy sqlalchemy
```

## Usage

```bash
python ingest.py              # index / update the vault
python ingest.py --rebuild    # wipe and re-index
python chat.py                # ask questions
```

The indexed folder is always `VAULT_PATH` from `.env`.

Inside the chat the answer streams in as Markdown, with a spinner while it searches (`Buscando en tus notas…`) and thinks (`Pensando…`), and the cited sources in a box below.

| Command / key | What it does |
|---|---|
| `/fuentes` | all chunks used in the last answer |
| `/fuentes N` | chunk N in full |
| `/notas` | every indexed note, by folder |
| `/limpiar` (alias `/reset`) · Ctrl+L | clear the screen and start a new conversation |
| `/ayuda` | list commands |
| `/salir` · Ctrl+D | exit |
| Ctrl+C | stop the current answer (the chat keeps running) |
| ↑ ↓ · Tab | question history (kept in `.chat_history` next to `chat.py`) · complete `/commands` |

## Development

```bash
pip install -r requirements-dev.txt
pytest                         # offline: Claude is faked, nothing is billed
```

## Structure

| File | Role |
|---|---|
| `config.py` | All settings (overridable via `.env`) |
| `rag/loader.py` | Reads vault files → LlamaIndex `Document`s with metadata |
| `rag/embeddings.py` | FastEmbed adapter for LlamaIndex |
| `rag/index.py` | Chunking + incremental sync into ChromaDB |
| `rag/engine.py` | Retrieval + Claude prompt with citations + chat history; `ask_stream()` streams the answer |
| `rag/terminal.py` | How the chat looks (rich): spinner, live Markdown, source boxes |
| `ingest.py` / `chat.py` | CLI entry points |

## Tuning

- Answers miss things → raise `TOP_K` or lower `MIN_SCORE`.
- Answers pull irrelevant notes → raise `MIN_SCORE`.
- Broad questions only see one note → lower `MAX_PER_NOTE` (max chunks per note in the top-k, default 3).
- Better quality, slower: `EMBED_MODEL=intfloat/multilingual-e5-large` (then `--rebuild`).
- Answers too shallow → `ANSWER_EFFORT=high` (more reasoning, more tokens). Default `medium`.
- Claude Haiku 5.5 rejects `temperature` / `top_p` / `top_k`; steer it with the prompt and `effort` instead.

## Next steps

- Web UI (Streamlit or FastAPI + simple frontend)
- Filter by folder/tag (`MetadataFilters` on `source` / `tags`)
- Hybrid search (BM25 + vectors) and a reranker
- Watch mode: re-ingest automatically when the vault changes (`watchdog`)
- Eval set: 20 questions with known answers to measure retrieval quality
