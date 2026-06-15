# LocalRAG Test Case Generator

LocalRAG is a fully local knowledge-base and test-case generation framework. It ingests requirement documents, strategy documents, test plans, templates, and other project files, builds a local RAG index, and answers questions or generates traceable test cases without external APIs, hosted models, or network calls.

## What it does

- Ingests `.txt`, `.md`, `.csv`, `.json`, `.html`, `.docx`, and basic `.pdf` text.
- Stores a persistent local knowledge base under `.localrag/`.
- Retrieves relevant context with a hybrid BM25 plus hashed TF-IDF vector search.
- Answers questions with source-grounded, extractive reasoning.
- Generates functional, negative, boundary, integration, and compliance-oriented test cases.
- Exposes both a CLI and a lightweight browser UI.

## Why no external model?

The project intentionally avoids external APIs and model downloads. The built-in `LocalLLM` is a deterministic local generation engine: it extracts requirements, ranks evidence from retrieved context, expands test ideas from requirement language, and produces structured test cases with traceability. This keeps the tool private, auditable, and runnable offline.

## Quick start

Requires Python 3.10+.

```bash
python -m localrag.cli ingest examples
python -m localrag.cli ask "What are the main login requirements?"
python -m localrag.cli generate "Generate test cases for login and account lockout"
python -m localrag.cli serve --port 8000
```

Then open:

```text
http://127.0.0.1:8000
```

## CLI

```bash
# Ingest files or folders
python -m localrag.cli ingest /path/to/requirements /path/to/templates

# Ask a question against the knowledge base
python -m localrag.cli ask "What risks are called out in the test strategy?"

# Generate test cases as Markdown
python -m localrag.cli generate "Generate test cases for password reset"

# Generate test cases as CSV
python -m localrag.cli generate "Generate regression tests for checkout" --format csv --output test_cases.csv

# Reset local index
python -m localrag.cli reset
```

## Web UI

```bash
python -m localrag.cli serve --host 127.0.0.1 --port 8000
```

The web UI lets you upload files, ask questions, and generate test cases from the indexed knowledge base.

## Repository layout

```text
localrag/
  app.py        # Local web app
  cli.py        # Command-line interface
  index.py      # Persistent knowledge base and retrieval
  local_llm.py  # Local answer and test generation engine
  parsers.py    # File text extraction
  text.py       # Tokenization, chunking, similarity helpers
examples/
  sample_requirements.md
  test_strategy.md
tests/
  test_smoke.py
```

## Notes

- The basic PDF extractor is intentionally dependency-free and works best for simple text PDFs. For complex scanned PDFs, convert OCR text to `.txt` or `.md` before ingestion.
- All data remains in the local filesystem.
- Generated test cases are drafts that should be reviewed by QA leads before execution.

