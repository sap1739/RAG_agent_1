from __future__ import annotations

import html
import json
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .index import KnowledgeBase
from .local_llm import LocalLLM
from .parsers import SUPPORTED_EXTENSIONS


class LocalRAGHandler(BaseHTTPRequestHandler):
    store_dir = Path(".localrag")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._html(self._page())
            return
        if parsed.path == "/api/stats":
            kb = KnowledgeBase(self.store_dir).load()
            self._json(kb.stats())
            return
        self.send_error(404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/ingest":
            self._handle_ingest()
            return
        if parsed.path == "/api/ask":
            self._handle_ask()
            return
        if parsed.path == "/api/generate":
            self._handle_generate()
            return
        self.send_error(404)

    def log_message(self, format: str, *args: object) -> None:
        print(f"[localrag] {self.address_string()} - {format % args}")

    def _handle_ingest(self) -> None:
        uploads = self._read_multipart_files()
        saved: list[Path] = []
        with tempfile.TemporaryDirectory(prefix="localrag_upload_") as temp_dir:
            temp_root = Path(temp_dir)
            for filename, content in uploads:
                filename = Path(filename).name
                if not filename or Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                target = temp_root / filename
                target.write_bytes(content)
                saved.append(target)
            kb = KnowledgeBase(self.store_dir).load()
            documents = kb.ingest_paths(saved)
        self._json({"ingested": len(documents), "documents": [doc.title for doc in documents]})

    def _handle_ask(self) -> None:
        payload = self._read_payload()
        question = payload.get("question", "").strip()
        kb = KnowledgeBase(self.store_dir).load()
        llm = LocalLLM()
        answer = llm.answer(question, kb.search(question, limit=6))
        self._json({"answer": answer.answer, "sources": answer.sources})

    def _handle_generate(self) -> None:
        payload = self._read_payload()
        prompt = payload.get("prompt", "").strip()
        kb = KnowledgeBase(self.store_dir).load()
        llm = LocalLLM()
        cases = llm.generate_test_cases(prompt, kb.search(prompt, limit=8), max_cases=12)
        self._json({"markdown": llm.render_markdown(cases), "cases": [case.__dict__ for case in cases]})

    def _read_payload(self) -> dict[str, str]:
        length = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(length).decode("utf-8", errors="ignore")
        content_type = self.headers.get("content-type", "")
        if "application/json" in content_type:
            return json.loads(raw or "{}")
        return {key: values[0] for key, values in parse_qs(raw).items()}

    def _read_multipart_files(self) -> list[tuple[str, bytes]]:
        length = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(length)
        content_type = self.headers.get("content-type", "")
        marker = "boundary="
        if marker not in content_type:
            return []
        boundary = content_type.split(marker, 1)[1].strip().strip('"')
        delimiter = ("--" + boundary).encode("utf-8")
        uploads: list[tuple[str, bytes]] = []
        for part in raw.split(delimiter):
            part = part.strip()
            if not part or part == b"--":
                continue
            if part.endswith(b"--"):
                part = part[:-2].strip()
            if b"\r\n\r\n" not in part:
                continue
            header_block, body = part.split(b"\r\n\r\n", 1)
            headers = header_block.decode("utf-8", errors="ignore")
            filename = self._header_param(headers, "filename")
            field_name = self._header_param(headers, "name")
            if field_name == "files" and filename:
                uploads.append((html.unescape(filename), body.rstrip(b"\r\n")))
        return uploads

    def _header_param(self, headers: str, name: str) -> str:
        pattern = f'{name}="'
        if pattern not in headers:
            return ""
        return headers.split(pattern, 1)[1].split('"', 1)[0]

    def _json(self, payload: object) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "application/json; charset=utf-8")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _html(self, body: str) -> None:
        encoded = body.encode("utf-8")
        self.send_response(200)
        self.send_header("content-type", "text/html; charset=utf-8")
        self.send_header("content-length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _page(self) -> str:
        stats = KnowledgeBase(self.store_dir).load().stats()
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>LocalRAG Test Case Generator</title>
  <style>
    :root {{
      color-scheme: light;
      --ink: #1b1f23;
      --muted: #5b6470;
      --line: #d8dee6;
      --panel: #f7f8fa;
      --accent: #0f766e;
      --accent-dark: #115e59;
      --warn: #9a3412;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--ink);
      background: #ffffff;
    }}
    header {{
      border-bottom: 1px solid var(--line);
      padding: 18px 28px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
    }}
    h1 {{ font-size: 20px; margin: 0; font-weight: 700; }}
    main {{
      display: grid;
      grid-template-columns: minmax(280px, 380px) 1fr;
      min-height: calc(100vh - 73px);
    }}
    aside {{
      border-right: 1px solid var(--line);
      padding: 24px;
      background: var(--panel);
    }}
    section {{ padding: 24px; }}
    label {{ display: block; font-weight: 650; margin: 0 0 8px; }}
    input[type="file"], textarea {{
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      font: inherit;
      background: #fff;
    }}
    textarea {{
      min-height: 124px;
      resize: vertical;
      line-height: 1.45;
    }}
    button {{
      border: 0;
      border-radius: 8px;
      padding: 11px 14px;
      background: var(--accent);
      color: #fff;
      font-weight: 700;
      cursor: pointer;
    }}
    button:hover {{ background: var(--accent-dark); }}
    .stack {{ display: grid; gap: 18px; }}
    .row {{ display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }}
    .metric {{
      border: 1px solid var(--line);
      background: #fff;
      padding: 12px;
      border-radius: 8px;
      min-width: 120px;
    }}
    .metric strong {{ display: block; font-size: 24px; }}
    .muted {{ color: var(--muted); font-size: 14px; }}
    .output {{
      white-space: pre-wrap;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      min-height: 260px;
      padding: 18px;
      line-height: 1.5;
      overflow: auto;
    }}
    .tabs {{ display: flex; gap: 8px; margin-bottom: 14px; }}
    .tab {{ background: #e8f3f1; color: #0f3f3a; }}
    .tab.active {{ background: var(--accent); color: #fff; }}
    @media (max-width: 820px) {{
      header {{ align-items: flex-start; flex-direction: column; }}
      main {{ grid-template-columns: 1fr; }}
      aside {{ border-right: 0; border-bottom: 1px solid var(--line); }}
    }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1>LocalRAG Test Case Generator</h1>
      <div class="muted">Private, offline knowledge-base Q&A and test generation</div>
    </div>
    <div class="row">
      <div class="metric"><strong id="docCount">{stats["documents"]}</strong><span class="muted">Documents</span></div>
      <div class="metric"><strong id="chunkCount">{stats["chunks"]}</strong><span class="muted">Chunks</span></div>
    </div>
  </header>
  <main>
    <aside class="stack">
      <form id="uploadForm" class="stack">
        <div>
          <label for="files">Knowledge-base files</label>
          <input id="files" name="files" type="file" multiple>
          <div class="muted">Supported: txt, md, csv, json, html, docx, basic pdf</div>
        </div>
        <button type="submit">Ingest Files</button>
      </form>
      <div id="status" class="muted"></div>
    </aside>
    <section>
      <div class="tabs">
        <button class="tab active" data-mode="ask" type="button">Ask</button>
        <button class="tab" data-mode="generate" type="button">Generate Tests</button>
      </div>
      <div class="stack">
        <div>
          <label id="promptLabel" for="prompt">Question</label>
          <textarea id="prompt" placeholder="What requirements apply to login?"></textarea>
        </div>
        <div class="row">
          <button id="runButton" type="button">Ask Knowledge Base</button>
        </div>
        <div id="output" class="output">Upload documents or ingest examples from the CLI, then ask a question.</div>
      </div>
    </section>
  </main>
  <script>
    const uploadForm = document.querySelector('#uploadForm');
    const statusBox = document.querySelector('#status');
    const output = document.querySelector('#output');
    const prompt = document.querySelector('#prompt');
    const runButton = document.querySelector('#runButton');
    const promptLabel = document.querySelector('#promptLabel');
    let mode = 'ask';

    document.querySelectorAll('.tab').forEach(tab => {{
      tab.addEventListener('click', () => {{
        document.querySelectorAll('.tab').forEach(item => item.classList.remove('active'));
        tab.classList.add('active');
        mode = tab.dataset.mode;
        promptLabel.textContent = mode === 'ask' ? 'Question' : 'Test generation prompt';
        runButton.textContent = mode === 'ask' ? 'Ask Knowledge Base' : 'Generate Test Cases';
        prompt.placeholder = mode === 'ask'
          ? 'What requirements apply to login?'
          : 'Generate test cases for login, lockout, and password reset';
      }});
    }});

    uploadForm.addEventListener('submit', async event => {{
      event.preventDefault();
      const data = new FormData(uploadForm);
      statusBox.textContent = 'Ingesting files...';
      const response = await fetch('/api/ingest', {{ method: 'POST', body: data }});
      const payload = await response.json();
      statusBox.textContent = `Ingested ${{payload.ingested}} document(s): ${{payload.documents.join(', ')}}`;
      await refreshStats();
    }});

    runButton.addEventListener('click', async () => {{
      const value = prompt.value.trim();
      if (!value) return;
      output.textContent = 'Thinking locally...';
      const response = await fetch(mode === 'ask' ? '/api/ask' : '/api/generate', {{
        method: 'POST',
        headers: {{ 'content-type': 'application/json' }},
        body: JSON.stringify(mode === 'ask' ? {{ question: value }} : {{ prompt: value }})
      }});
      const payload = await response.json();
      output.textContent = mode === 'ask'
        ? `${{payload.answer}}\\n\\nSources:\\n${{payload.sources.join('\\n')}}`
        : payload.markdown;
    }});

    async function refreshStats() {{
      const response = await fetch('/api/stats');
      const stats = await response.json();
      document.querySelector('#docCount').textContent = stats.documents;
      document.querySelector('#chunkCount').textContent = stats.chunks;
    }}
  </script>
</body>
</html>"""


def run_server(*, host: str, port: int, store_dir: Path) -> None:
    handler = type("ConfiguredLocalRAGHandler", (LocalRAGHandler,), {"store_dir": store_dir})
    server = ThreadingHTTPServer((host, port), handler)
    print(f"LocalRAG running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping LocalRAG.")
    finally:
        server.server_close()
