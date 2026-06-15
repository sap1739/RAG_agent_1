from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def run_server(*, host: str, port: int, store_dir: Path) -> None:
    """Launch the Streamlit workbench from the CLI."""
    app_path = Path(__file__).with_name("streamlit_app.py")
    environment = os.environ.copy()
    environment["LOCALRAG_STORE"] = str(store_dir)
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.address",
        host,
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
        "--theme.base",
        "light",
        "--theme.primaryColor",
        "#E31937",
        "--theme.backgroundColor",
        "#f6f7f9",
        "--theme.secondaryBackgroundColor",
        "#ffffff",
        "--theme.textColor",
        "#151515",
    ]
    print(f"LocalRAG Streamlit UI running at http://{host}:{port}")
    raise SystemExit(subprocess.run(command, env=environment, check=False).returncode)
