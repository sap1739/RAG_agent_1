from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass

from .index import SearchResult
from .text import split_sentences, tokenize


REQUIREMENT_RE = re.compile(
    r"\b(shall|should|must|needs? to|required|requirement|acceptance criteria|user story|verify|validate|ensure)\b",
    re.I,
)
RISK_RE = re.compile(r"\b(error|fail|invalid|timeout|risk|security|performance|boundary|limit|unauthorized)\b", re.I)


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[str]


@dataclass
class TestCase:
    id: str
    title: str
    objective: str
    preconditions: str
    steps: list[str]
    expected_result: str
    priority: str
    category: str
    source: str


class LocalLLM:
    """Deterministic local language engine for grounded answers and QA drafts."""

    def answer(self, question: str, results: list[SearchResult]) -> Answer:
        if not results:
            return Answer(
                question=question,
                answer="I could not find relevant knowledge-base content for that question.",
                sources=[],
            )

        question_terms = set(tokenize(question))
        ranked_sentences: list[tuple[float, str, str]] = []
        for result in results:
            for sentence in split_sentences(result.chunk.text):
                if self._is_heading_or_title(sentence):
                    continue
                sentence_terms = set(tokenize(sentence))
                overlap = len(question_terms & sentence_terms)
                if overlap == 0 and not REQUIREMENT_RE.search(sentence):
                    continue
                score = result.score + overlap * 0.35 + (0.15 if REQUIREMENT_RE.search(sentence) else 0)
                ranked_sentences.append((score, sentence, result.chunk.source))

        ranked_sentences.sort(key=lambda item: item[0], reverse=True)
        selected: list[str] = []
        sources: list[str] = []
        for _, sentence, source in ranked_sentences[:6]:
            if sentence not in selected:
                selected.append(sentence)
            if source not in sources:
                sources.append(source)

        if not selected:
            selected = [results[0].chunk.text[:700].strip()]
            sources = [results[0].chunk.source]

        response = " ".join(selected)
        return Answer(question=question, answer=response, sources=sources)

    def generate_test_cases(self, prompt: str, results: list[SearchResult], *, max_cases: int = 12) -> list[TestCase]:
        requirements = self._extract_requirements(results)
        if not requirements and results:
            requirements = [(results[0].chunk.text[:500], results[0].chunk.source)]
        cases: list[TestCase] = []
        for index, (requirement, source) in enumerate(requirements[:max_cases], start=1):
            category = self._category(requirement)
            priority = self._priority(requirement)
            title = self._title(requirement, category)
            cases.append(
                TestCase(
                    id=f"TC-{index:03d}",
                    title=title,
                    objective=f"Verify that {self._clean_requirement(requirement)}",
                    preconditions=self._preconditions(requirement),
                    steps=self._steps(requirement, category),
                    expected_result=self._expected(requirement, category),
                    priority=priority,
                    category=category,
                    source=source,
                )
            )

        if cases and len(cases) < max_cases:
            cases.extend(self._risk_variants(cases, max_cases=max_cases))
        return cases[:max_cases]

    def render_markdown(self, cases: list[TestCase]) -> str:
        if not cases:
            return "No test cases could be generated from the available knowledge-base content."
        sections: list[str] = ["# Generated Test Cases", ""]
        for case in cases:
            sections.extend(
                [
                    f"## {case.id}: {case.title}",
                    "",
                    f"- Priority: {case.priority}",
                    f"- Category: {case.category}",
                    f"- Objective: {case.objective}",
                    f"- Preconditions: {case.preconditions}",
                    "- Steps:",
                ]
            )
            sections.extend(f"  {step_number}. {step}" for step_number, step in enumerate(case.steps, start=1))
            sections.extend(
                [
                    f"- Expected Result: {case.expected_result}",
                    f"- Source: {case.source}",
                    "",
                ]
            )
        return "\n".join(sections).strip() + "\n"

    def render_csv(self, cases: list[TestCase]) -> str:
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "id",
                "title",
                "objective",
                "preconditions",
                "steps",
                "expected_result",
                "priority",
                "category",
                "source",
            ]
        )
        for case in cases:
            writer.writerow(
                [
                    case.id,
                    case.title,
                    case.objective,
                    case.preconditions,
                    "\n".join(case.steps),
                    case.expected_result,
                    case.priority,
                    case.category,
                    case.source,
                ]
            )
        return output.getvalue()

    def _extract_requirements(self, results: list[SearchResult]) -> list[tuple[str, str]]:
        extracted: list[tuple[str, str]] = []
        seen: set[str] = set()
        for result in results:
            for sentence in split_sentences(result.chunk.text):
                if self._is_heading_or_title(sentence):
                    continue
                normalized = sentence.lower()
                if normalized in seen:
                    continue
                if REQUIREMENT_RE.search(sentence) or RISK_RE.search(sentence):
                    extracted.append((sentence, result.chunk.source))
                    seen.add(normalized)
        return extracted

    def _category(self, requirement: str) -> str:
        lowered = requirement.lower()
        if any(term in lowered for term in ("unauthorized", "role", "permission", "security", "password")):
            return "Security"
        if any(term in lowered for term in ("limit", "boundary", "maximum", "minimum", "threshold")):
            return "Boundary"
        if any(term in lowered for term in ("error", "invalid", "fail", "timeout")):
            return "Negative"
        if any(term in lowered for term in ("integration", "api", "external", "database")):
            return "Integration"
        if any(term in lowered for term in ("performance", "load", "response time")):
            return "Performance"
        return "Functional"

    def _priority(self, requirement: str) -> str:
        lowered = requirement.lower()
        if any(term in lowered for term in ("must", "shall", "critical", "security", "payment", "login")):
            return "High"
        if any(term in lowered for term in ("should", "risk", "timeout", "boundary")):
            return "Medium"
        return "Low"

    def _title(self, requirement: str, category: str) -> str:
        cleaned = self._clean_requirement(requirement)
        words = cleaned.split()
        title = " ".join(words[:10]).rstrip(".,;:")
        return f"{category}: {title[:90]}"

    def _clean_requirement(self, requirement: str) -> str:
        cleaned = re.sub(r"^\s*[-*#\d.)]+", "", requirement).strip()
        marker = re.search(r"\b(?:REQ|AC|FR|NFR|BR|US)[-_][A-Z0-9-]+:", cleaned)
        if marker:
            cleaned = cleaned[marker.start() :]
        cleaned = cleaned.rstrip(".")
        return cleaned[:450]

    def _preconditions(self, requirement: str) -> str:
        lowered = requirement.lower()
        if "login" in lowered or "password" in lowered:
            return "User account and required credentials are available in the test environment."
        if "api" in lowered or "integration" in lowered:
            return "Required service endpoints, test data, and integration credentials are configured."
        return "Requirement document is approved and relevant test data is available."

    def _steps(self, requirement: str, category: str) -> list[str]:
        cleaned = self._clean_requirement(requirement)
        base = [
            "Identify the referenced requirement and prepare matching test data.",
            f"Execute the workflow or validation path for: {cleaned}",
            "Capture actual results, messages, audit records, and generated outputs.",
        ]
        if category == "Negative":
            base.insert(1, "Submit invalid, missing, or conflicting input values.")
        elif category == "Boundary":
            base.insert(1, "Run the scenario at minimum, maximum, and just-outside-limit values.")
        elif category == "Security":
            base.insert(1, "Attempt the scenario with authorized and unauthorized user roles.")
        elif category == "Integration":
            base.insert(1, "Trigger the scenario through the integrated component or API boundary.")
        elif category == "Performance":
            base.insert(1, "Run the scenario under the expected workload profile.")
        return base

    def _expected(self, requirement: str, category: str) -> str:
        cleaned = self._clean_requirement(requirement)
        if category == "Negative":
            return f"The system rejects invalid behavior gracefully and still satisfies: {cleaned}"
        if category == "Boundary":
            return f"The system accepts valid boundary values, rejects invalid boundary values, and satisfies: {cleaned}"
        if category == "Security":
            return f"Only permitted users can complete the action, unauthorized access is blocked, and the requirement is met: {cleaned}"
        return f"The observed behavior matches the requirement: {cleaned}"

    def _risk_variants(self, cases: list[TestCase], *, max_cases: int) -> list[TestCase]:
        variants: list[TestCase] = []
        for case in cases:
            if len(cases) + len(variants) >= max_cases:
                break
            if case.category == "Functional":
                variants.append(
                    TestCase(
                        id=f"TC-{len(cases) + len(variants) + 1:03d}",
                        title=f"Negative: {case.title.removeprefix('Functional: ')}",
                        objective=case.objective.replace("Verify that", "Verify that invalid input does not bypass"),
                        preconditions=case.preconditions,
                        steps=[
                            "Prepare invalid, incomplete, or unauthorized input for the same requirement.",
                            *case.steps[1:],
                        ],
                        expected_result="The system blocks the invalid path and shows a clear recoverable error.",
                        priority="Medium",
                        category="Negative",
                        source=case.source,
                    )
                )
        return variants

    def _is_heading_or_title(self, sentence: str) -> bool:
        cleaned = sentence.strip()
        if cleaned.startswith("#"):
            return True
        words = cleaned.split()
        if len(words) <= 5 and "requirement" in cleaned.lower() and not re.search(r"\b(must|shall|should)\b", cleaned, re.I):
            return True
        return False
