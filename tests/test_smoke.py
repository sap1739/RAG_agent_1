from pathlib import Path

from localrag.index import KnowledgeBase
from localrag.local_llm import LocalLLM


def test_ingest_ask_and_generate(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "requirements.md").write_text(
        """
        REQ-001: The application must allow users to log in with email and password.
        REQ-002: The application shall lock the account after five failed login attempts.
        REQ-003: Unauthorized users must not access account settings.
        """,
        encoding="utf-8",
    )

    kb = KnowledgeBase(tmp_path / "store").load()
    ingested = kb.ingest_paths([docs])
    assert len(ingested) == 1
    assert kb.stats()["chunks"] >= 1

    llm = LocalLLM()
    results = kb.search("login account lockout")
    answer = llm.answer("What are the login lockout requirements?", results)
    assert "lock" in answer.answer.lower()

    cases = llm.generate_test_cases("Generate login test cases", results, max_cases=5)
    assert cases
    assert any(case.category in {"Functional", "Security", "Negative"} for case in cases)

