from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from localrag.index import KnowledgeBase
from localrag.local_llm import LocalLLM, TestCase
from localrag.parsers import SUPPORTED_EXTENSIONS


st.set_page_config(
    page_title="LocalRAG Test Case Generator",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    inject_styles()
    st.markdown(
        """
        <div class="hero">
          <div>
            <div class="eyebrow">Local QA Intelligence Workbench</div>
            <h1>LocalRAG Test Case Generator</h1>
            <p>Source-backed requirement Q&A and organized test-case generation. Runs locally without external model calls.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_sidebar()
    ask_tab, generate_tab, kb_tab = st.tabs(["Ask", "Generate Test Cases", "Knowledge Base"])

    with ask_tab:
        render_ask_tab()

    with generate_tab:
        render_generate_tab()

    with kb_tab:
        render_knowledge_base_tab()


def render_sidebar() -> None:
    knowledge_base = kb()
    stats = knowledge_base.stats()
    documents = document_rows(knowledge_base)

    st.sidebar.markdown('<div class="sidebar-title">Knowledge Base</div>', unsafe_allow_html=True)
    st.sidebar.caption("Manage local documents and index health.")
    st.sidebar.markdown(
        f"""
        <div class="kb-grid">
          <div class="kb-stat"><span>Documents</span><strong>{stats["documents"]}</strong></div>
          <div class="kb-stat"><span>Chunks</span><strong>{stats["chunks"]}</strong></div>
          <div class="kb-stat"><span>Terms</span><strong>{stats["terms"]}</strong></div>
          <div class="kb-stat"><span>Avg words</span><strong>{stats["average_chunk_length"]}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.markdown('<div class="section-label">Ingest files</div>', unsafe_allow_html=True)
    uploaded_files = st.sidebar.file_uploader(
        "Requirement docs, test strategy, test plan, templates",
        accept_multiple_files=True,
        type=sorted(extension.lstrip(".") for extension in SUPPORTED_EXTENSIONS),
        label_visibility="collapsed",
    )
    st.sidebar.caption("Supported: txt, md, csv, json, html, docx, basic pdf.")
    ingest_clicked = st.sidebar.button("Ingest selected files", type="primary", use_container_width=True)
    if ingest_clicked:
        documents = ingest_uploads(uploaded_files or [])
        st.sidebar.success(f"Ingested {len(documents)} document(s).")
        st.rerun()

    st.sidebar.markdown('<div class="section-label">Indexed documents</div>', unsafe_allow_html=True)
    if documents:
        for document in documents[:12]:
            with st.sidebar.container(border=True):
                st.markdown(f"**{shorten_text(str(document['title']), 42)}**")
                st.caption(f"{int(document['characters']):,} characters")
        if len(documents) > 12:
            st.sidebar.caption(f"Showing 12 of {len(documents)} documents.")
    else:
        st.sidebar.info("No documents ingested yet.")

    with st.sidebar.expander("Maintenance", expanded=False):
        st.caption("Reset removes the local index and uploaded knowledge-base files.")
        if st.button("Reset knowledge base", use_container_width=True):
            knowledge_base.reset()
            st.warning("Knowledge base reset.")
            st.rerun()


def render_ask_tab() -> None:
    st.markdown("### Ask a Source-Backed Question")
    query = st.text_area(
        "Question",
        placeholder="What are the login lockout requirements?",
        height=130,
        key="ask_query",
    )
    columns = st.columns([1.2, 1, 5])
    limit = columns[0].slider("Context chunks", min_value=3, max_value=20, value=8)
    ask_clicked = columns[1].button("Ask", type="primary", use_container_width=True)

    if ask_clicked and query.strip():
        knowledge_base = kb()
        llm = LocalLLM()
        results = knowledge_base.search(llm.answer_search_query(query), limit=limit)
        answer = llm.answer(query, results)
        st.session_state["last_answer"] = answer
        st.session_state["last_answer_results"] = results

    answer = st.session_state.get("last_answer")
    results = st.session_state.get("last_answer_results", [])
    if not answer:
        st.info("Ask a question to see a grounded answer, source list, and retrieved evidence.")
        return

    st.markdown("#### Answer")
    with st.container(border=True):
        st.markdown(answer.answer)

    st.markdown("#### Sources")
    if answer.sources:
        for source in answer.sources:
            st.code(source, language=None)
    else:
        st.write("No sources found.")

    render_evidence(results)


def render_generate_tab() -> None:
    st.markdown("### Generate Organized Test Cases")
    prompt = st.text_area(
        "Generation prompt",
        placeholder="Generate login, password reset, account lockout, and audit test cases.",
        height=130,
        key="generate_prompt",
    )

    controls = st.columns([1.2, 1.2, 1, 4])
    max_cases = controls[0].slider("Max cases", min_value=3, max_value=25, value=12)
    limit = controls[1].slider("Context chunks", min_value=6, max_value=40, value=30, key="generate_limit")
    generate_clicked = controls[2].button("Generate", type="primary", use_container_width=True)

    if generate_clicked and prompt.strip():
        knowledge_base = kb()
        llm = LocalLLM()
        results = knowledge_base.search(llm.generation_search_query(prompt), limit=limit)
        cases = llm.generate_test_cases(prompt, results, max_cases=max_cases)
        st.session_state["cases"] = cases
        st.session_state["case_results"] = results

    cases: list[TestCase] = st.session_state.get("cases", [])
    if not cases:
        st.info("Generate test cases to see metrics, filters, a table, and detailed case cards.")
        return

    render_case_metrics(cases)
    filtered_cases = render_case_filters(cases)
    render_case_table(filtered_cases)
    render_case_details(filtered_cases)
    render_downloads(cases)
    render_evidence(st.session_state.get("case_results", []))


def render_knowledge_base_tab() -> None:
    knowledge_base = kb()
    st.markdown("### Indexed Documents")
    rows = document_rows(knowledge_base)
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("No documents have been ingested.")

    st.divider()
    st.markdown("### Search the Index")
    query = st.text_input("Search query", placeholder="password reset expired link")
    if query.strip():
        render_evidence(knowledge_base.search(query, limit=10))


def render_evidence(results: list[Any]) -> None:
    if not results:
        st.markdown("#### Retrieved Evidence")
        st.info("No retrieved evidence available.")
        return

    st.markdown("#### Retrieved Evidence")
    rows = [
        {
            "score": round(result.score, 3),
            "bm25": round(result.bm25_score, 3),
            "vector": round(result.vector_score, 3),
            "semantic": round(result.semantic_score, 3),
            "source": Path(result.chunk.source).name,
            "text": result.chunk.text[:500],
        }
        for result in results
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def render_case_metrics(cases: list[TestCase]) -> None:
    priority_counts = count_by(cases, "priority")
    type_counts = count_by(cases, "test_type")
    coverage_counts = count_by(cases, "category")
    columns = st.columns(5)
    columns[0].metric("Total", len(cases))
    columns[1].metric("Critical", priority_counts.get("Critical", 0))
    columns[2].metric("High", priority_counts.get("High", 0))
    columns[3].metric("Negative", coverage_counts.get("Negative", 0))
    columns[4].metric("Reconciliation", type_counts.get("Data Reconciliation", 0))


def render_case_filters(cases: list[TestCase]) -> list[TestCase]:
    priorities = sorted({case.priority for case in cases})
    test_types = sorted({case.test_type for case in cases})
    coverages = sorted({case.category for case in cases})
    columns = st.columns(3)
    selected_priority = columns[0].multiselect("Priority", priorities, default=priorities)
    selected_type = columns[1].multiselect("Type", test_types, default=test_types)
    selected_coverage = columns[2].multiselect("Coverage", coverages, default=coverages)
    text_filter = st.text_input("Filter text", placeholder="audit, reset, boundary, customer")

    if not selected_priority or not selected_type or not selected_coverage:
        return []

    selected_priority_set = set(selected_priority)
    selected_type_set = set(selected_type)
    selected_coverage_set = set(selected_coverage)

    filtered = [
        case
        for case in cases
        if case.priority in selected_priority_set
        and case.test_type in selected_type_set
        and case.category in selected_coverage_set
    ]
    if text_filter.strip():
        needle = text_filter.lower()
        filtered = [
            case
            for case in filtered
            if needle
            in " ".join(
                [
                    case.title,
                    case.description,
                    case.expected_result,
                    case.requirement_id,
                    case.workflow,
                    case.test_type,
                ]
            ).lower()
        ]
    return filtered


def render_case_table(cases: list[TestCase]) -> None:
    if not cases:
        st.warning("No test cases match the current filters.")
        return
    st.dataframe(pd.DataFrame(case_rows(cases)), use_container_width=True, hide_index=True)


def render_case_details(cases: list[TestCase]) -> None:
    st.markdown("#### Case Details")
    for case in cases:
        with st.expander(f"{case.id} · {case.priority} · {case.test_type} · {case.title}"):
            st.markdown(f"**Description:** {case.description}")
            st.markdown(f"**Requirement ID:** {case.requirement_id}")
            st.markdown(f"**Workflow/Table:** {case.workflow}")
            st.markdown(f"**Preconditions:** {case.preconditions}")
            st.markdown(f"**Test data:** {case.test_data}")
            st.markdown("**Steps:**")
            for index, step in enumerate(case.steps, start=1):
                st.write(f"{index}. {step}")
            st.markdown(f"**Expected results:** {case.expected_result}")
            st.markdown(f"**Reasoning:** {case.reasoning}")
            st.markdown(f"**Automation candidate:** {case.automation_candidate}")
            st.markdown(f"**Traceability:** {case.traceability_notes}")
            st.caption(case.source)


def render_downloads(cases: list[TestCase]) -> None:
    llm = LocalLLM()
    csv_data = pd.DataFrame(case_rows(cases)).to_csv(index=False)
    columns = st.columns([1, 1, 4])
    columns[0].download_button(
        "Download CSV",
        data=csv_data,
        file_name="generated_test_cases.csv",
        mime="text/csv",
        use_container_width=True,
    )
    columns[1].download_button(
        "Download Markdown",
        data=llm.render_markdown(cases),
        file_name="generated_test_cases.md",
        mime="text/markdown",
        use_container_width=True,
    )


def case_rows(cases: list[TestCase]) -> list[dict[str, str]]:
    return [
        {
            "test_case_id": case.id,
            "test_case": case.title,
            "description": case.description,
            "steps": "\n".join(f"{index}. {step}" for index, step in enumerate(case.steps, start=1)),
            "expected_results": case.expected_result,
            "type": case.test_type,
            "priority": case.priority,
            "coverage": case.category,
            "requirement_id": case.requirement_id,
            "workflow": case.workflow,
            "test_data": case.test_data,
            "automation": case.automation_candidate,
            "traceability_notes": case.traceability_notes,
            "source": Path(case.source).name,
        }
        for case in cases
    ]


def ingest_uploads(uploaded_files: list[Any]) -> list[Any]:
    upload_dir = store_dir() / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for uploaded in uploaded_files:
        filename = sanitize_filename(uploaded.name)
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            continue
        content = uploaded.getvalue()
        digest = hashlib.sha1(content).hexdigest()[:10]
        target = upload_dir / f"{Path(filename).stem}_{digest}{suffix}"
        target.write_bytes(content)
        saved_paths.append(target)
    return kb().ingest_paths(saved_paths) if saved_paths else []


def document_rows(knowledge_base: KnowledgeBase) -> list[dict[str, Any]]:
    return [
        {
            "title": document.title,
            "characters": document.characters,
            "source": document.source,
        }
        for document in sorted(knowledge_base.documents.values(), key=lambda item: item.title.lower())
    ]


def count_by(cases: list[TestCase], field: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for case in cases:
        key = getattr(case, field)
        counts[key] = counts.get(key, 0) + 1
    return counts


def kb() -> KnowledgeBase:
    return KnowledgeBase(store_dir()).load()


def store_dir() -> Path:
    return Path(os.environ.get("LOCALRAG_STORE", ".localrag"))


def sanitize_filename(value: str) -> str:
    name = Path(value).name.strip() or "upload.txt"
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(name).stem).strip("._") or "upload"
    suffix = Path(name).suffix.lower()
    return f"{stem}{suffix}"


def shorten_text(value: str, max_length: int) -> str:
    if len(value) <= max_length:
        return value
    return value[: max_length - 1].rstrip() + "..."


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --lr-bg: #f5f7fa;
            --lr-panel: #ffffff;
            --lr-ink: #151515;
            --lr-muted: #626a73;
            --lr-line: #d9dde3;
            --lr-soft: #fff1f3;
            --lr-accent: #E31937;
            --lr-accent-dark: #9f1230;
            --lr-charcoal: #24272b;
        }
        html, body, [data-testid="stAppViewContainer"] {
            background: var(--lr-bg);
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        .stDeployButton {
            display: none;
        }
        h1, h2, h3, h4, h5, h6,
        p, label, span,
        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] * {
            color: var(--lr-ink);
        }
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] *,
        .st-emotion-cache-1avcm0n,
        .st-emotion-cache-1avcm0n * {
            color: var(--lr-muted);
        }
        .block-container {
            max-width: 1420px;
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
        }
        .hero {
            border: 1px solid var(--lr-line);
            border-top: 4px solid var(--lr-accent);
            border-radius: 10px;
            background: var(--lr-panel);
            padding: 22px 24px;
            margin-bottom: 18px;
            box-shadow: 0 12px 28px rgba(23, 32, 38, 0.06);
        }
        .hero h1 {
            margin: 4px 0 6px;
            font-size: 1.75rem;
            line-height: 1.2;
            letter-spacing: 0;
            color: var(--lr-ink);
        }
        .hero p {
            margin: 0;
            color: var(--lr-muted);
            font-size: 0.98rem;
            line-height: 1.45;
        }
        .eyebrow {
            color: var(--lr-accent);
            font-size: 0.77rem;
            font-weight: 800;
            letter-spacing: 0;
            text-transform: uppercase;
        }
        [data-testid="stSidebar"] {
            background: #f0f2f5;
            border-right: 1px solid var(--lr-line);
            min-width: 360px;
            width: 360px;
        }
        [data-testid="stSidebar"] > div:first-child {
            padding: 1.15rem 1.05rem 1.6rem;
        }
        [data-testid="stSidebar"] hr {
            margin: 0.75rem 0;
        }
        .sidebar-title {
            color: var(--lr-ink);
            font-size: 1.08rem;
            font-weight: 800;
            line-height: 1.2;
            margin-bottom: 2px;
        }
        .section-label {
            margin: 1.05rem 0 0.45rem;
            color: var(--lr-charcoal);
            font-size: 0.78rem;
            font-weight: 850;
            letter-spacing: 0;
            text-transform: uppercase;
        }
        .kb-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 8px;
            margin: 12px 0 6px;
        }
        .kb-stat {
            min-height: 74px;
            border: 1px solid var(--lr-line);
            border-radius: 8px;
            background: var(--lr-panel);
            padding: 10px 11px;
            box-shadow: 0 4px 12px rgba(21, 21, 21, 0.04);
        }
        .kb-stat span {
            display: block;
            color: var(--lr-muted);
            font-size: 0.74rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .kb-stat strong {
            display: block;
            margin-top: 8px;
            color: var(--lr-ink);
            font-size: 1.35rem;
            line-height: 1;
        }
        [data-testid="stFileUploader"] {
            border: 1px dashed #bccad5;
            border-radius: 8px;
            background: #f8fafc;
            padding: 8px;
        }
        [data-testid="stFileUploader"] section,
        [data-testid="stFileUploaderDropzone"] {
            background: #ffffff;
            color: var(--lr-ink);
        }
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] span,
        [data-testid="stFileUploader"] p {
            color: var(--lr-muted);
        }
        [data-baseweb="textarea"] textarea,
        [data-baseweb="input"] input {
            background: #ffffff;
            color: var(--lr-ink);
            border-color: #c8d4dd;
        }
        [data-baseweb="textarea"] textarea::placeholder,
        [data-baseweb="input"] input::placeholder {
            color: #71808c;
            opacity: 1;
        }
        .stButton > button,
        .stDownloadButton > button {
            border-radius: 7px;
            min-height: 2.45rem;
            font-weight: 750;
        }
        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="secondary"] {
            background: var(--lr-accent);
            border: 1px solid var(--lr-accent);
        }
        .stButton > button[kind="primary"] *,
        .stDownloadButton > button[kind="secondary"] * {
            color: #ffffff !important;
        }
        .stButton > button[kind="secondary"] {
            background: #ffffff;
            border: 1px solid #cfd6de;
        }
        .stButton > button[kind="secondary"] * {
            color: var(--lr-charcoal) !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid var(--lr-line);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 10px 14px;
            font-weight: 750;
            color: var(--lr-muted);
        }
        .stTabs [aria-selected="true"] p {
            color: var(--lr-accent);
            font-weight: 850;
        }
        [data-testid="stMetric"] {
            background: #f8fafc;
            border: 1px solid #d9e1e7;
            border-radius: 8px;
            padding: 12px;
        }
        div[data-testid="stExpander"] {
            border-radius: 8px;
            background: var(--lr-panel);
        }
        [data-testid="stDataFrame"] {
            border: 1px solid var(--lr-line);
            border-radius: 8px;
            overflow: hidden;
        }
        @media (max-width: 900px) {
            [data-testid="stSidebar"] {
                min-width: auto;
                width: auto;
            }
            .hero {
                padding: 18px;
            }
            .hero h1 {
                font-size: 1.45rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
