from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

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
    st.title("LocalRAG Test Case Generator")
    st.caption("Local knowledge-base Q&A and structured test-case generation. No external model calls.")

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

    st.sidebar.header("Knowledge Base")
    left, right = st.sidebar.columns(2)
    left.metric("Documents", stats["documents"])
    right.metric("Chunks", stats["chunks"])
    left.metric("Terms", stats["terms"])
    right.metric("Avg words", stats["average_chunk_length"])

    st.sidebar.divider()
    st.sidebar.subheader("Ingest Files")
    uploaded_files = st.sidebar.file_uploader(
        "Requirement docs, test strategy, test plan, templates",
        accept_multiple_files=True,
        type=sorted(extension.lstrip(".") for extension in SUPPORTED_EXTENSIONS),
    )
    ingest_clicked = st.sidebar.button("Ingest selected files", use_container_width=True)
    if ingest_clicked:
        documents = ingest_uploads(uploaded_files or [])
        st.sidebar.success(f"Ingested {len(documents)} document(s).")
        st.rerun()

    if st.sidebar.button("Reset knowledge base", use_container_width=True):
        knowledge_base.reset()
        st.sidebar.warning("Knowledge base reset.")
        st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("Documents")
    documents = document_rows(knowledge_base)
    if documents:
        for document in documents[:12]:
            with st.sidebar.expander(document["title"], expanded=False):
                st.write(f"Characters: {document['characters']:,}")
                st.code(document["source"], language=None)
    else:
        st.sidebar.info("No documents ingested yet.")


def render_ask_tab() -> None:
    st.subheader("Ask a Source-Backed Question")
    query = st.text_area(
        "Question",
        placeholder="What are the login lockout requirements?",
        height=130,
        key="ask_query",
    )
    columns = st.columns([1, 1, 4])
    limit = columns[0].slider("Context chunks", min_value=3, max_value=12, value=6)
    ask_clicked = columns[1].button("Ask", type="primary", use_container_width=True)

    if ask_clicked and query.strip():
        knowledge_base = kb()
        results = knowledge_base.search(query, limit=limit)
        answer = LocalLLM().answer(query, results)
        st.session_state["last_answer"] = answer
        st.session_state["last_answer_results"] = results

    answer = st.session_state.get("last_answer")
    results = st.session_state.get("last_answer_results", [])
    if not answer:
        st.info("Ask a question to see a grounded answer, source list, and retrieved evidence.")
        return

    st.markdown("#### Answer")
    st.success(answer.answer)

    st.markdown("#### Sources")
    if answer.sources:
        for source in answer.sources:
            st.code(source, language=None)
    else:
        st.write("No sources found.")

    render_evidence(results)


def render_generate_tab() -> None:
    st.subheader("Generate Organized Test Cases")
    prompt = st.text_area(
        "Generation prompt",
        placeholder="Generate login, password reset, account lockout, and audit test cases.",
        height=130,
        key="generate_prompt",
    )

    controls = st.columns([1, 1, 1, 3])
    max_cases = controls[0].slider("Max cases", min_value=3, max_value=25, value=12)
    limit = controls[1].slider("Context chunks", min_value=3, max_value=12, value=8, key="generate_limit")
    generate_clicked = controls[2].button("Generate", type="primary", use_container_width=True)

    if generate_clicked and prompt.strip():
        knowledge_base = kb()
        results = knowledge_base.search(prompt, limit=limit)
        cases = LocalLLM().generate_test_cases(prompt, results, max_cases=max_cases)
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
    st.subheader("Indexed Documents")
    rows = document_rows(knowledge_base)
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.info("No documents have been ingested.")

    st.divider()
    st.subheader("Search the Index")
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
            "source": Path(result.chunk.source).name,
            "text": result.chunk.text[:500],
        }
        for result in results
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)


def render_case_metrics(cases: list[TestCase]) -> None:
    priority_counts = count_by(cases, "priority")
    category_counts = count_by(cases, "category")
    columns = st.columns(5)
    columns[0].metric("Total", len(cases))
    columns[1].metric("High", priority_counts.get("High", 0))
    columns[2].metric("Medium", priority_counts.get("Medium", 0))
    columns[3].metric("Security", category_counts.get("Security", 0))
    columns[4].metric("Negative", category_counts.get("Negative", 0))


def render_case_filters(cases: list[TestCase]) -> list[TestCase]:
    priorities = sorted({case.priority for case in cases})
    categories = sorted({case.category for case in cases})
    columns = st.columns(3)
    selected_priority = columns[0].multiselect("Priority", priorities, default=priorities)
    selected_category = columns[1].multiselect("Category", categories, default=categories)
    text_filter = columns[2].text_input("Filter text", placeholder="audit, reset, boundary")

    filtered = [
        case
        for case in cases
        if case.priority in selected_priority and case.category in selected_category
    ]
    if text_filter.strip():
        needle = text_filter.lower()
        filtered = [
            case
            for case in filtered
            if needle in " ".join([case.title, case.objective, case.expected_result]).lower()
        ]
    return filtered


def render_case_table(cases: list[TestCase]) -> None:
    if not cases:
        st.warning("No test cases match the current filters.")
        return
    rows = [
        {
            "id": case.id,
            "title": case.title,
            "priority": case.priority,
            "category": case.category,
            "objective": case.objective,
            "expected_result": case.expected_result,
            "source": Path(case.source).name,
        }
        for case in cases
    ]
    st.dataframe(rows, use_container_width=True, hide_index=True)


def render_case_details(cases: list[TestCase]) -> None:
    st.markdown("#### Case Details")
    for case in cases:
        with st.expander(f"{case.id} · {case.priority} · {case.category} · {case.title}"):
            st.markdown(f"**Objective:** {case.objective}")
            st.markdown(f"**Preconditions:** {case.preconditions}")
            st.markdown("**Steps:**")
            for index, step in enumerate(case.steps, start=1):
                st.write(f"{index}. {step}")
            st.markdown(f"**Expected result:** {case.expected_result}")
            st.caption(case.source)


def render_downloads(cases: list[TestCase]) -> None:
    llm = LocalLLM()
    columns = st.columns([1, 1, 4])
    columns[0].download_button(
        "Download CSV",
        data=llm.render_csv(cases),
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


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stMetric"] {
            background: #f8fafc;
            border: 1px solid #d9e1e7;
            border-radius: 8px;
            padding: 12px;
        }
        [data-testid="stSidebar"] {
            background: #f4f6f8;
        }
        div[data-testid="stExpander"] {
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
