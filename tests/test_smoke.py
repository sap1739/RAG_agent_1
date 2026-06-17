from pathlib import Path

from localrag.index import KnowledgeBase
from localrag.local_llm import LocalLLM


def test_ingest_ask_and_generate(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "requirements.md").write_text(
        """
        REQ-BAL-001: ACCOUNT_BALANCE amount fields must match between Informatica target
        and ADB target with tolerance of 0.01 CAD for decimal rounding differences.
        Currency code must not be transformed.
        REQ-AUD-001: Every ADB target record must contain LOAD_RUN_ID, SOURCE_SYSTEM_CD,
        CREATED_TS, and UPDATED_TS audit columns.
        REQ-SRC-001: The CTRE application must read Input_Settlement.csv from the secure
        landing folder and compare it against Core_Settlement_Table.
        The target output must be published to Azure Databricks as
        Reconciliation_Summary_CTRE.csv and Matched_Transactions_CTRE.csv.
        """,
        encoding="utf-8",
    )

    kb = KnowledgeBase(tmp_path / "store").load()
    ingested = kb.ingest_paths([docs])
    assert len(ingested) == 1
    assert kb.stats()["chunks"] >= 1

    llm = LocalLLM()
    results = kb.search("account balance tolerance audit columns")
    answer = llm.answer("What are the account balance tolerance requirements?", results)
    assert "tolerance" in answer.answer.lower()

    source_target_question = "What is the source and target for CTRE application?"
    source_target_results = kb.search(llm.answer_search_query(source_target_question), limit=8)
    source_target_answer = llm.answer(source_target_question, source_target_results)
    assert "**Source / Input**" in source_target_answer.answer
    assert "**Target / Output**" in source_target_answer.answer
    assert "Input_Settlement.csv" in source_target_answer.answer
    assert "Reconciliation_Summary_CTRE.csv" in source_target_answer.answer

    cases = llm.generate_test_cases("Generate account balance reconciliation test cases", results, max_cases=6)
    assert cases
    assert any(case.test_type == "Data Accuracy" for case in cases)
    assert any(case.category in {"Positive", "Negative", "Boundary"} for case in cases)
    assert all(case.description and case.steps and case.expected_result for case in cases)
