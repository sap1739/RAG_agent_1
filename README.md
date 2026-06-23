# LocalRAG Test Case Generator

LocalRAG is a fully local knowledge-base and test-case generation framework. It ingests requirement documents, strategy documents, test plans, templates, and other project files, builds a local RAG index, and answers questions or generates traceable test cases without external APIs, hosted models, or network calls.

## What it does

- Ingests `.txt`, `.md`, `.csv`, `.json`, `.html`, `.docx`, and basic `.pdf` text.
- Stores a persistent local knowledge base under `.localrag/`.
- Retrieves relevant context with a hybrid local search stack: BM25, hashed vectors, and scikit-learn TF-IDF/TruncatedSVD semantic scoring.
- Answers questions with source-grounded, extractive reasoning.
- Generates execution-ready test cases using a QA template: test case, description, steps, expected results, type, priority, data, automation candidacy, and traceability.
- Exposes both a CLI and a Streamlit browser workbench.

## Why no external model?

The project intentionally avoids external APIs and model downloads. The built-in `LocalLLM` is a deterministic local QA reasoning engine: it extracts requirements, ranks evidence from retrieved context, identifies data-migration validation facets, expands positive/negative/boundary scenarios, and produces structured test cases with measurable expected results and traceability. Retrieval uses local `scikit-learn` TF-IDF plus latent semantic analysis-style scoring, not hosted embeddings. This keeps the tool private, auditable, and runnable offline.

## Quick start

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

```bash
python -m localrag.cli ingest examples
python -m localrag.cli ask "What are the main login requirements?"
python -m localrag.cli generate "Generate test cases for login and account lockout"
python -m localrag.cli serve --port 8501
```

Then open:

```text
http://127.0.0.1:8501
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

## Streamlit UI

```bash
python -m localrag.cli serve --host 127.0.0.1 --port 8501
```

The Streamlit workbench lets you upload files, inspect indexed documents, ask source-backed questions, search retrieved evidence, generate organized test cases, filter by priority/category, and download CSV or Markdown outputs.

## Windows one-click launcher

On Windows, double-click:

```text
run_localrag_windows.cmd
```

Or run it from Command Prompt:

```bat
run_localrag_windows.cmd
```

The script creates a local `.venv`, installs `requirements.txt`, and starts the app at:

```text
http://127.0.0.1:8501
```

Generated test cases include:

- `test_case_id`
- `test_case`
- `description`
- `steps`
- `expected_results`
- `type`
- `priority`
- `requirement_id`
- `workflow`
- `test_data`
- `automation_candidate`
- `traceability_notes`

## Repository layout

```text
localrag/
  app.py        # Streamlit launcher used by the CLI
  cli.py        # Command-line interface
  index.py      # Persistent knowledge base and retrieval
  local_llm.py  # Local answer and test generation engine
  parsers.py    # File text extraction
  streamlit_app.py # Streamlit workbench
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
