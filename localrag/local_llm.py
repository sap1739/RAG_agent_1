from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path

from .index import SearchResult
from .text import split_sentences, tokenize


REQUIREMENT_RE = re.compile(
    r"\b(shall|should|must|needs? to|required|acceptance criteria|user story|verify|validate|ensure)\b",
    re.I,
)
ACTION_RE = re.compile(r"\b(shall|should|must|needs? to|required|verify|validate|ensure|match|reconcile|exclude|reject|mask|process|load|publish|capture|record|contain)\b", re.I)
RISK_RE = re.compile(
    r"\b(error|fail|failed|invalid|timeout|risk|security|performance|boundary|limit|unauthorized|reject|duplicate|mismatch|null)\b",
    re.I,
)
REQ_ID_RE = re.compile(r"\b(?:REQ|AC|FR|NFR|BR|US|CR|ST|MAP)[-_][A-Z0-9-]+", re.I)
TABLE_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]*(?:_TGT|_SRC|_DIM|_FACT|_REF|_CTRL|_CONTROL)?\b")
FIELD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_(?:id|cd|code|amt|ts|date|flag|count|status|key|name|type|pct|percentage|number|reason|time|message)\b", re.I)


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[str]


@dataclass
class TestCase:
    id: str
    requirement_id: str
    workflow: str
    title: str
    description: str
    preconditions: str
    test_data: str
    steps: list[str]
    expected_result: str
    priority: str
    category: str
    test_type: str
    reasoning: str
    automation_candidate: str
    traceability_notes: str
    source: str


@dataclass(frozen=True)
class RequirementContext:
    text: str
    source: str
    requirement_id: str
    workflow: str
    tables: list[str]
    fields: list[str]


class LocalLLM:
    """Deterministic local QA reasoning engine for grounded answers and test design."""

    def generation_search_query(self, prompt: str) -> str:
        return (
            f"{prompt} shall must validate reject reconcile audit batch requirement system source target "
            "positive negative boundary duplicate count field mapping expected result business rule acceptance criteria"
        )

    def answer_search_query(self, question: str) -> str:
        if self._is_source_target_question(question):
            return (
                f"{question} source target input output source system target system source file target output "
                "legacy Informatica Oracle Azure Databricks ADB landing outbound workflow application requirement"
            )
        return question

    def answer(self, question: str, results: list[SearchResult]) -> Answer:
        if not results:
            return Answer(
                question=question,
                answer="I could not find relevant knowledge-base content for that question.",
                sources=[],
            )

        filtered_results = self._answer_results(results)
        entity = self._requested_entity(question)
        exact_entity_found = self._entity_found(entity, filtered_results)

        if self._is_source_target_question(question):
            return self._source_target_answer(question, filtered_results, entity, exact_entity_found)

        question_terms = set(tokenize(question))
        ranked_sentences: list[tuple[float, str, str]] = []
        for result in filtered_results:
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

        response = self._format_general_answer(selected, entity, exact_entity_found)
        return Answer(question=question, answer=response, sources=sources)

    def _source_target_answer(
        self,
        question: str,
        results: list[SearchResult],
        entity: str | None,
        exact_entity_found: bool,
    ) -> Answer:
        sources: list[str] = []
        source_items: list[str] = []
        target_items: list[str] = []
        evidence: list[str] = []

        for result in results[:10]:
            if result.chunk.source not in sources:
                sources.append(result.chunk.source)
            chunk_text = result.chunk.text
            source_items.extend(self._extract_source_items(chunk_text))
            target_items.extend(self._extract_target_items(chunk_text))
            for sentence in split_sentences(chunk_text):
                lowered = sentence.lower()
                if any(term in lowered for term in ("source", "target", "input", "output", "settlement", "adb", "databricks", "legacy", "landing", "outbound")):
                    if not self._is_heading_or_title(sentence) and not self._is_low_value_source_target_sentence(sentence):
                        evidence.append(sentence)

        source_items = self._unique_text(source_items)[:8]
        target_items = self._unique_text(target_items)[:8]
        evidence = self._unique_text(evidence)[:5]

        notes: list[str] = []
        if entity and not exact_entity_found:
            notes.append(f"I did not find an exact reference to `{entity}` in the indexed knowledge base. The answer below is based on the closest retrieved application/context.")
        if not source_items:
            source_items = ["Not explicitly identified in the retrieved context."]
        if not target_items:
            target_items = ["Not explicitly identified in the retrieved context."]

        lines = ["### Answer", ""]
        if notes:
            lines.extend([f"> {note}" for note in notes])
            lines.append("")
        lines.extend(["**Source / Input**"])
        lines.extend(f"- {item}" for item in source_items)
        lines.extend(["", "**Target / Output**"])
        lines.extend(f"- {item}" for item in target_items)
        if evidence:
            lines.extend(["", "**Evidence Used**"])
            lines.extend(f"- {item}" for item in evidence)
        return Answer(question=question, answer="\n".join(lines), sources=sources)

    def _format_general_answer(self, selected: list[str], entity: str | None, exact_entity_found: bool) -> str:
        lines = ["### Answer", ""]
        if entity and not exact_entity_found:
            lines.extend(
                [
                    f"> I did not find an exact reference to `{entity}` in the indexed knowledge base.",
                    "",
                ]
            )
        if not selected:
            lines.append("I could not find enough grounded evidence to answer confidently.")
            return "\n".join(lines)
        lines.extend(f"- {sentence}" for sentence in selected[:5])
        return "\n".join(lines)

    def _answer_results(self, results: list[SearchResult]) -> list[SearchResult]:
        non_training = [
            result
            for result in results
            if not self._is_training_reference(Path(result.chunk.source).name.lower())
        ]
        return non_training or results

    def _is_source_target_question(self, question: str) -> bool:
        lowered = question.lower()
        return ("source" in lowered and "target" in lowered) or "source and target" in lowered

    def _requested_entity(self, question: str) -> str | None:
        match = re.search(r"\bfor\s+(.+?)(?:\s+application|\s+app|\?|$)", question, flags=re.I)
        if match:
            entity = match.group(1).strip(" .?\"'")
            return entity if entity else None
        return None

    def _entity_found(self, entity: str | None, results: list[SearchResult]) -> bool:
        if not entity:
            return True
        needle = entity.lower()
        return any(
            needle in result.chunk.text.lower() or needle in Path(result.chunk.source).name.lower()
            for result in results
        )

    def _extract_source_items(self, text: str) -> list[str]:
        items: list[str] = []
        lowered = text.lower()
        if "legacy platform" in lowered or "legacy informatica" in lowered:
            items.append("Legacy Informatica / Oracle / upstream file outputs")
        if "secure landing folder" in lowered:
            items.append("Transaction input files from the secure landing folder")
        if "upstream payment channels" in lowered:
            items.append("Upstream payment channels: mobile banking, card networks, ATM switch and branch teller systems")
        for pattern in (
            r"\bInput_[A-Za-z0-9_]+(?:\.(?:csv|dat|txt|xml|json))",
            r"\bCore_Settlement_Table\b",
            r"\bCORE_BANKING\.Settlement\b",
        ):
            items.extend(re.findall(pattern, text))
        for sentence in split_sentences(text):
            if self._is_low_value_source_target_sentence(sentence):
                continue
            if any(term in sentence.lower() for term in ("source file", "input file", "landing/", "legacy", "upstream")):
                items.append(sentence)
        return items

    def _extract_target_items(self, text: str) -> list[str]:
        items: list[str] = []
        lowered = text.lower()
        if "new platform" in lowered or "azure databricks" in lowered or "adb target" in lowered:
            items.append("Azure Databricks Delta/Lakehouse target")
        for pattern in (
            r"\bMatched_Transactions_[A-Z0-9_]+\.(?:csv|dat|txt|xml|json)",
            r"\bUnmatched_Transactions_[A-Z0-9_]+\.(?:csv|dat|txt|xml|json)",
            r"\bRejected_Transactions_[A-Z0-9_]+\.(?:csv|dat|txt|xml|json)",
            r"\bReconciliation_Summary_[A-Z0-9_]+\.(?:csv|dat|txt|xml|json)",
            r"\b[A-Z][A-Z0-9_]*_TGT\b",
        ):
            items.extend(re.findall(pattern, text))
        for sentence in split_sentences(text):
            if self._is_low_value_source_target_sentence(sentence):
                continue
            if any(term in sentence.lower() for term in ("target system", "target output", "outbound/", "publish", "dashboard-ready", "adb target", "databricks")):
                items.append(sentence)
        return items

    def _is_low_value_source_target_sentence(self, sentence: str) -> bool:
        lowered = sentence.lower()
        if "source files and target outputs" in lowered:
            return True
        if re.match(r"^(critical|high|medium|low)\s+[a-z]{2,4}-\d+", lowered):
            return True
        return len(sentence) > 180 and any(token in lowered for token in ("input_", "source")) and any(
            token in lowered for token in ("matched_", "unmatched_", "target", "outbound")
        )

    def _unique_text(self, values: list[str]) -> list[str]:
        seen: set[str] = set()
        unique_values: list[str] = []
        for value in values:
            cleaned = re.sub(r"\s+", " ", value).strip(" -|")
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                unique_values.append(cleaned)
        return unique_values

    def generate_test_cases(self, prompt: str, results: list[SearchResult], *, max_cases: int = 12) -> list[TestCase]:
        requirements = self._extract_requirements(prompt, results)
        if not requirements:
            requirements = [
                RequirementContext(
                    text=prompt.strip() or (results[0].chunk.text[:500] if results else ""),
                    source=results[0].chunk.source if results else "User prompt",
                    requirement_id="REQ-ASSUMED",
                    workflow="Workflow/Table not specified",
                    tables=[],
                    fields=[],
                )
            ]

        cases: list[TestCase] = []
        for requirement in requirements:
            plan = self._scenario_plan(requirement)
            for scenario in plan:
                if len(cases) >= max_cases:
                    break
                cases.append(self._build_case(len(cases) + 1, requirement, scenario))
            if len(cases) >= max_cases:
                break
        return cases

    def render_markdown(self, cases: list[TestCase]) -> str:
        if not cases:
            return "No test cases could be generated from the available knowledge-base content."
        sections: list[str] = ["# Generated Test Cases", ""]
        for case in cases:
            sections.extend(
                [
                    f"## {case.id}: {case.title}",
                    "",
                    f"- Requirement ID: {case.requirement_id}",
                    f"- Workflow/Table: {case.workflow}",
                    f"- Priority: {case.priority}",
                    f"- Type: {case.test_type}",
                    f"- Description: {case.description}",
                    f"- Preconditions: {case.preconditions}",
                    f"- Test Data: {case.test_data}",
                    "- Steps:",
                ]
            )
            sections.extend(f"  {step_number}. {step}" for step_number, step in enumerate(case.steps, start=1))
            sections.extend(
                [
                    f"- Expected Result: {case.expected_result}",
                    f"- Reasoning: {case.reasoning}",
                    f"- Automation Candidate: {case.automation_candidate}",
                    f"- Traceability: {case.traceability_notes}",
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
                "test_case",
                "requirement_id",
                "workflow",
                "description",
                "steps",
                "expected_results",
                "type",
                "priority",
                "preconditions",
                "test_data",
                "reasoning",
                "automation_candidate",
                "traceability_notes",
                "source",
            ]
        )
        for case in cases:
            writer.writerow(
                [
                    case.title,
                    case.requirement_id,
                    case.workflow,
                    case.description,
                    "\n".join(case.steps),
                    case.expected_result,
                    case.test_type,
                    case.priority,
                    case.preconditions,
                    case.test_data,
                    case.reasoning,
                    case.automation_candidate,
                    case.traceability_notes,
                    case.source,
                ]
            )
        return output.getvalue()

    def _extract_requirements(self, prompt: str, results: list[SearchResult]) -> list[RequirementContext]:
        prompt_terms = {
            term
            for term in tokenize(prompt)
            if term not in {"generate", "test", "case", "cases", "tc", "please"}
        }
        candidates: list[tuple[float, str, str]] = []
        prompt = prompt.strip()
        if self._looks_like_requirement(prompt):
            candidates.append((100.0, prompt, "User prompt"))

        for result in results:
            source_name = Path(result.chunk.source).name.lower()
            source_penalty = self._source_extraction_weight(source_name)
            for sentence in self._split_requirement_candidates(result.chunk.text):
                if self._is_heading_or_title(sentence):
                    continue
                if not self._looks_like_requirement(sentence):
                    continue
                candidate_terms = set(tokenize(sentence))
                overlap = len(prompt_terms & candidate_terms)
                relevance = overlap * 0.75
                score = (result.score * source_penalty) + relevance
                if prompt_terms and overlap == 0:
                    score -= 0.65
                if REQ_ID_RE.search(sentence):
                    score += 1.6
                if ACTION_RE.search(sentence):
                    score += 0.35
                if re.search(r"\bsystem\s+shall\b", sentence, re.I):
                    score += 2.0
                if re.search(r"\bTS-\d+\b", sentence, re.I):
                    score -= 1.2
                candidates.append((score, sentence, result.chunk.source))

        if any(not self._is_training_reference(Path(source).name.lower()) for _, _, source in candidates):
            candidates = [
                candidate
                for candidate in candidates
                if not self._is_training_reference(Path(candidate[2]).name.lower())
            ]

        candidates.sort(key=lambda item: item[0], reverse=True)
        seen: set[str] = set()
        requirements: list[RequirementContext] = []
        for _, text, source in candidates:
            cleaned = self._clean_requirement(text)
            key = re.sub(r"\W+", " ", cleaned.lower()).strip()
            if not key or key in seen or len(cleaned.split()) < 6:
                continue
            seen.add(key)
            requirements.append(self._context(cleaned, source))
            if len(requirements) >= 8:
                break
        return requirements

    def _split_requirement_candidates(self, text: str) -> list[str]:
        normalized = re.sub(r"\s+(?=(?:REQ|AC|FR|NFR|BR|US|MAP|CR)[-_][A-Z0-9-]+:?)", "\n", text)
        normalized = re.sub(r"\s+(?=\d+\.\s+[A-Z])", "\n", normalized)
        candidates: list[str] = []
        for block in re.split(r"\n+", normalized):
            candidates.extend(split_sentences(block))
        return [candidate.strip(" -*") for candidate in candidates if candidate.strip()]

    def _looks_like_requirement(self, sentence: str) -> bool:
        if self._is_heading_or_title(sentence):
            return False
        if self._is_document_metadata(sentence):
            return False
        if REQ_ID_RE.search(sentence) and ACTION_RE.search(sentence):
            return True
        return bool(ACTION_RE.search(sentence) or RISK_RE.search(sentence))

    def _context(self, requirement: str, source: str) -> RequirementContext:
        requirement_id = self._requirement_id(requirement)
        fields = self._unique(FIELD_RE.findall(requirement))[:8]
        field_set = {field.upper() for field in fields}
        tables = [
            table
            for table in self._unique(TABLE_RE.findall(requirement), preserve_case=True)
            if table.upper() not in field_set
        ][:4]
        workflow = self._workflow(requirement, tables, source)
        return RequirementContext(
            text=requirement,
            source=source,
            requirement_id=requirement_id,
            workflow=workflow,
            tables=tables,
            fields=fields,
        )

    def _scenario_plan(self, requirement: RequirementContext) -> list[dict[str, str]]:
        facets = self._facets(requirement.text)
        scenarios: list[dict[str, str]] = []

        if "schema" in facets:
            scenarios.extend(
                [
                    {"type": "Schema", "coverage": "Positive"},
                    {"type": "Schema", "coverage": "Negative"},
                    {"type": "Data Governance", "coverage": "Positive"},
                ]
            )
        if "reconciliation" in facets:
            scenarios.extend(
                [
                    {"type": "Data Reconciliation", "coverage": "Positive"},
                    {"type": "Completeness", "coverage": "Positive"},
                    {"type": "Data Accuracy", "coverage": "Positive"},
                    {"type": "Duplicate Check", "coverage": "Negative"},
                    {"type": "Boundary", "coverage": "Boundary"},
                ]
            )
        if "financial" in facets:
            scenarios.extend(
                [
                    {"type": "Data Accuracy", "coverage": "Positive"},
                    {"type": "Boundary", "coverage": "Boundary"},
                    {"type": "Negative", "coverage": "Negative"},
                ]
            )
        if "batch" in facets:
            scenarios.extend(
                [
                    {"type": "Batch Control", "coverage": "Positive"},
                    {"type": "Negative", "coverage": "Negative"},
                    {"type": "Audit", "coverage": "Positive"},
                ]
            )
        if "audit" in facets:
            scenarios.extend(
                [
                    {"type": "Audit", "coverage": "Positive"},
                    {"type": "Lineage", "coverage": "Positive"},
                    {"type": "Boundary", "coverage": "Boundary"},
                ]
            )
        if "privacy" in facets:
            scenarios.extend(
                [
                    {"type": "Security/Data Privacy", "coverage": "Positive"},
                    {"type": "Security/Data Privacy", "coverage": "Negative"},
                    {"type": "Compliance", "coverage": "Positive"},
                ]
            )
        if "reject" in facets:
            scenarios.extend(
                [
                    {"type": "Reference Integrity", "coverage": "Positive"},
                    {"type": "Negative", "coverage": "Negative"},
                    {"type": "Data Quality Gate", "coverage": "Negative"},
                ]
            )
        if "file" in facets:
            scenarios.extend(
                [
                    {"type": "File Validation", "coverage": "Positive"},
                    {"type": "Negative", "coverage": "Negative"},
                    {"type": "Audit", "coverage": "Positive"},
                ]
            )
        if "xml" in facets:
            scenarios.extend(
                [
                    {"type": "XML/XSD Validation", "coverage": "Positive"},
                    {"type": "Negative", "coverage": "Negative"},
                    {"type": "Data Quality Gate", "coverage": "Negative"},
                ]
            )
        if "watermark" in facets:
            scenarios.extend(
                [
                    {"type": "Incremental Load", "coverage": "Positive"},
                    {"type": "Boundary", "coverage": "Boundary"},
                    {"type": "Operational Control", "coverage": "Negative"},
                ]
            )
        if "reporting" in facets:
            scenarios.extend(
                [
                    {"type": "Reporting", "coverage": "Positive"},
                    {"type": "Reporting Accuracy", "coverage": "Positive"},
                    {"type": "Boundary", "coverage": "Boundary"},
                ]
            )
        if "duplicate" in facets:
            scenarios.extend(
                [
                    {"type": "Duplicate Check", "coverage": "Negative"},
                    {"type": "Data Quality Gate", "coverage": "Negative"},
                    {"type": "Completeness", "coverage": "Positive"},
                ]
            )

        if not scenarios:
            scenarios = [
                {"type": "Functional", "coverage": "Positive"},
                {"type": "Negative", "coverage": "Negative"},
                {"type": "Boundary", "coverage": "Boundary"},
            ]

        return self._dedupe_scenarios(scenarios)

    def _build_case(self, index: int, requirement: RequirementContext, scenario: dict[str, str]) -> TestCase:
        test_type = scenario["type"]
        coverage = scenario["coverage"]
        prefix = self._case_prefix(test_type)
        case_id = f"TC-{prefix}-{index:03d}"
        title = self._case_title(requirement, test_type, coverage)
        description = self._description(requirement, test_type, coverage)
        return TestCase(
            id=case_id,
            requirement_id=requirement.requirement_id,
            workflow=requirement.workflow,
            title=title,
            description=description,
            preconditions=self._preconditions(requirement, test_type),
            test_data=self._test_data(requirement, test_type, coverage),
            steps=self._steps(requirement, test_type, coverage),
            expected_result=self._expected(requirement, test_type, coverage),
            priority=self._priority(requirement.text, test_type),
            category=coverage,
            test_type=test_type,
            reasoning=self._reasoning(requirement, test_type, coverage),
            automation_candidate=self._automation_candidate(test_type),
            traceability_notes=self._traceability(requirement, test_type),
            source=requirement.source,
        )

    def _facets(self, text: str) -> set[str]:
        lowered = text.lower()
        facets: set[str] = set()
        if any(term in lowered for term in ("schema", "logical data model", "data type", "nullable", "column")):
            facets.add("schema")
        if any(term in lowered for term in ("match", "reconcile", "source count", "target count", "matched count", "mismatched", "source-to-target")):
            facets.add("reconciliation")
        if any(term in lowered for term in ("amount", "balance", "cad", "currency", "tolerance", "decimal")):
            facets.add("financial")
        if any(term in lowered for term in ("batch", "workflow", "started", "completed", "failed", "restart", "rerun")):
            facets.add("batch")
        if any(term in lowered for term in ("audit", "load_run_id", "source_system_cd", "created_ts", "updated_ts", "lineage")):
            facets.add("audit")
        if any(term in lowered for term in ("pii", "sin", "mask", "masked", "sensitive", "privacy", "clear-text", "restricted output")):
            facets.add("privacy")
        if any(term in lowered for term in ("reject", "invalid", "unknown", "reference", "malformed")):
            facets.add("reject")
        if any(term in lowered for term in ("file naming", "fixed-width", "fixed width", "layout", "record length", "header", "trailer", "checksum", "unsupported extension", "delimiter", "inbound file")):
            facets.add("file")
        if any(term in lowered for term in ("xml", "xsd")):
            facets.add("xml")
        if any(term in lowered for term in ("watermark", "incremental", "last_updated_ts")):
            facets.add("watermark")
        if any(term in lowered for term in ("report", "summary", "pass percentage", "metrics")):
            facets.add("reporting")
        if any(term in lowered for term in ("duplicate", "business key")):
            facets.add("duplicate")
        return facets

    def _case_title(self, requirement: RequirementContext, test_type: str, coverage: str) -> str:
        target = requirement.workflow
        if test_type == "Data Reconciliation":
            return f"{requirement.requirement_id} - Validate source-to-target record count reconciliation for {target}"
        if test_type == "Completeness":
            return f"{requirement.requirement_id} - Validate key-level completeness for {target}"
        if test_type == "Data Accuracy":
            return f"{requirement.requirement_id} - Validate field-level data accuracy for {target}"
        if test_type == "Boundary":
            return f"{requirement.requirement_id} - Validate boundary and edge-condition handling for {target}"
        if test_type == "Negative":
            return f"{requirement.requirement_id} - Validate invalid or failed-condition handling for {target}"
        if test_type == "Security/Data Privacy":
            return f"{requirement.requirement_id} - Validate sensitive data protection for {target}"
        if test_type == "Batch Control":
            return f"{requirement.requirement_id} - Validate batch control status for {target}"
        if test_type == "Audit":
            return f"{requirement.requirement_id} - Validate mandatory audit and run-control fields for {target}"
        if test_type == "XML/XSD Validation":
            return f"{requirement.requirement_id} - Validate XML feed structure against approved XSD"
        if test_type == "File Validation":
            return f"{requirement.requirement_id} - Validate inbound file layout and parsing rules"
        if test_type == "Duplicate Check":
            return f"{requirement.requirement_id} - Validate duplicate business key detection for {target}"
        return f"{requirement.requirement_id} - Validate {test_type.lower()} behavior for {target}"

    def _description(self, requirement: RequirementContext, test_type: str, coverage: str) -> str:
        if coverage.lower() == test_type.lower():
            label = f"{test_type} test"
        else:
            label = f"{coverage} {test_type} test"
        return (
            f"{label} to verify the requirement condition: "
            f"{requirement.text}"
        )

    def _preconditions(self, requirement: RequirementContext, test_type: str) -> str:
        base = [
            "Requirement, mapping rules and test strategy are approved.",
            "Legacy Informatica/source output and Azure Databricks target output are available for the same RUN_DATE/BUSINESS_DATE.",
        ]
        if test_type in {"Batch Control", "Operational Control", "Audit", "Lineage"}:
            base.append("Batch control and audit tables are accessible for the selected RUN_ID.")
        if test_type in {"File Validation", "XML/XSD Validation"}:
            base.append("Approved file layout/XSD and inbound test feed are available.")
        if test_type in {"Security/Data Privacy", "Compliance"}:
            base.append("DIT/lower-environment data masking rules are configured and approved.")
        return " ".join(base)

    def _test_data(self, requirement: RequirementContext, test_type: str, coverage: str) -> str:
        fields = ", ".join(requirement.fields) if requirement.fields else "business keys, run date and mapped fields from the requirement"
        if coverage == "Negative":
            return f"Invalid, missing, duplicate or malformed records covering {fields}; include reject/control-table verification data."
        if coverage == "Boundary":
            return f"Boundary data for {fields}, including nulls, zero values, max/min dates, timestamp edge cases and tolerance edge values where applicable."
        return f"Valid source and target records for {fields} using the same RUN_DATE/BUSINESS_DATE and RUN_ID."

    def _steps(self, requirement: RequirementContext, test_type: str, coverage: str) -> list[str]:
        key_fields = self._key_fields(requirement)
        target = requirement.workflow
        if test_type == "Data Reconciliation":
            return [
                f"Identify source and ADB target datasets for {target} for the same RUN_DATE/BUSINESS_DATE.",
                f"Apply the requirement filters and join keys: {key_fields}.",
                "Run source count and target count queries using the same filter criteria.",
                "Compare total count, matched count, missing-in-source count and missing-in-target count.",
                "Document any mismatch with sample keys and supporting query output.",
            ]
        if test_type == "Completeness":
            return [
                f"Extract distinct business keys from source and target for {target}.",
                "Perform EXCEPT/MINUS comparison from source to target.",
                "Perform EXCEPT/MINUS comparison from target to source.",
                "Review missing, extra or duplicate keys with RUN_ID/BUSINESS_DATE evidence.",
            ]
        if test_type == "Data Accuracy":
            return [
                f"Join source and ADB target records for {target} using {key_fields}.",
                f"Compare mapped fields: {self._field_list(requirement)}.",
                "Apply stated tolerance rules for amount/decimal fields where applicable.",
                "Flag field-level mismatches and attach sample records to the test evidence.",
            ]
        if test_type == "Boundary":
            return [
                "Prepare records at boundary values: null, blank, zero, maximum length, minimum/maximum dates and tolerance threshold.",
                f"Execute the workflow/load for {target}.",
                "Validate accepted boundary records are loaded correctly.",
                "Validate out-of-bound records are rejected or flagged according to the requirement.",
            ]
        if test_type == "Negative":
            return [
                "Prepare invalid records covering bad reference values, malformed values, missing mandatory keys or failed control conditions.",
                f"Run the workflow/load for {target}.",
                "Verify invalid records are not loaded to the curated/target table.",
                "Verify reject/control output captures reason code, source file/table, RUN_ID and business key.",
            ]
        if test_type == "Batch Control":
            return [
                f"Trigger or identify workflow execution for {target}.",
                "Query batch control using workflow identifier and RUN_ID.",
                "Validate status transitions STARTED, COMPLETED or FAILED.",
                "Validate mandatory zero-row or failed-control scenarios are not marked COMPLETED.",
            ]
        if test_type in {"Audit", "Lineage"}:
            return [
                f"Query target records for {target} for the selected RUN_ID.",
                "Validate LOAD_RUN_ID, SOURCE_SYSTEM_CD, CREATED_TS and UPDATED_TS are populated.",
                "Tie LOAD_RUN_ID back to the batch control entry.",
                "Validate UPDATED_TS is greater than or equal to CREATED_TS where both are present.",
            ]
        if test_type == "Security/Data Privacy":
            return [
                "Identify sensitive fields referenced by the requirement.",
                "Query lower-environment source, staging and target outputs.",
                "Validate masked values are used for SIN, email, phone or other PII fields.",
                "Search output, reject and reconciliation artifacts for clear-text leakage.",
            ]
        if test_type == "File Validation":
            return [
                "Prepare inbound file records matching the approved layout.",
                "Run the parser/load process.",
                "Validate parsed columns, positions, lengths and mandatory fields.",
                "Validate invalid record length is rejected with file name and line number.",
            ]
        if test_type == "XML/XSD Validation":
            return [
                "Prepare valid and invalid XML feed samples.",
                "Run XSD validation before transformation.",
                "Validate valid XML records proceed to transformation.",
                "Validate XSD-failed records are rejected and not written to curated target.",
            ]
        if test_type == "Duplicate Check":
            return [
                f"Prepare duplicate business key records using {key_fields}.",
                "Run duplicate detection before target load.",
                "Validate duplicate records are sent to reject output with reason code.",
                "Validate duplicate records are excluded from the target table.",
            ]
        if test_type in {"Reporting", "Reporting Accuracy"}:
            return [
                "Generate reconciliation summary for the workflow/run.",
                "Validate required metrics are present: source count, target count, matched, mismatched, missing-in-source, missing-in-target and pass percentage.",
                "Recalculate metrics independently from detail tables.",
                "Compare report values against independently calculated values.",
            ]
        return [
            "Review the requirement and identify input, processing and output checkpoints.",
            f"Execute the workflow or validation path for {target}.",
            "Capture actual results, logs, control-table entries and output records.",
            "Compare actual behavior with the documented acceptance criteria.",
        ]

    def _expected(self, requirement: RequirementContext, test_type: str, coverage: str) -> str:
        target = requirement.workflow
        if test_type == "Data Reconciliation":
            return f"Source and target counts for {target} reconcile exactly, with no missing or extra business keys unless a documented tolerance/exclusion exists."
        if test_type == "Data Accuracy":
            return f"Mapped field values match between legacy/Informatica output and ADB target for {target}; tolerance rules are honored only where explicitly defined."
        if test_type == "Completeness":
            return f"No required business key is missing from either side for {target}; duplicate or extra keys are reported as defects."
        if test_type == "Boundary":
            return "Valid boundary records are processed correctly, invalid boundary records are rejected/flagged, and all outcomes are evidenced with keys and RUN_ID."
        if test_type == "Negative":
            return "Invalid or failed-control records are excluded from the target, captured in reject/control output with a measurable reason, and do not corrupt reconciliation results."
        if test_type == "Batch Control":
            return "Batch control records contain the expected workflow status and timing; failed or zero-row mandatory loads are not incorrectly marked COMPLETED."
        if test_type in {"Audit", "Lineage"}:
            return "Mandatory audit fields are populated for every target record and LOAD_RUN_ID ties back to the corresponding batch control run."
        if test_type == "Security/Data Privacy":
            return "Sensitive fields are masked in lower environments and no clear-text values appear in target, reject, audit or reconciliation outputs."
        if test_type == "File Validation":
            return "Records matching the approved file layout are parsed correctly; malformed or invalid-length records are rejected with file name and line number."
        if test_type == "XML/XSD Validation":
            return "Valid XML passes XSD validation and invalid XML is rejected before transformation; failed records are not present in curated target."
        if test_type == "Duplicate Check":
            return "Duplicate business keys are detected before load, rejected with reason code and excluded from target output."
        if test_type in {"Reporting", "Reporting Accuracy"}:
            return "The reconciliation report includes all required metrics and each metric matches independently calculated values for the same workflow/run."
        return f"Observed behavior for {target} satisfies the requirement with measurable evidence."

    def _priority(self, requirement: str, test_type: str) -> str:
        lowered = requirement.lower()
        if test_type in {"Data Accuracy", "Data Reconciliation", "Duplicate Check", "Security/Data Privacy", "Operational Control"}:
            return "Critical"
        if any(term in lowered for term in ("financial", "amount", "balance", "pii", "sin", "duplicate", "mandatory", "must not")):
            return "Critical"
        if test_type in {"Schema", "Completeness", "Audit", "Batch Control", "Reference Integrity", "Data Quality Gate"}:
            return "High"
        if test_type in {"Reporting", "Boundary", "Lineage", "Compliance"}:
            return "Medium"
        return "High" if REQUIREMENT_RE.search(requirement) else "Medium"

    def _reasoning(self, requirement: RequirementContext, test_type: str, coverage: str) -> str:
        return (
            f"{test_type} coverage is required because the requirement references "
            f"{self._field_list(requirement)} and must be validated with traceable {coverage.lower()} evidence."
        )

    def _automation_candidate(self, test_type: str) -> str:
        if test_type in {
            "Data Reconciliation",
            "Data Accuracy",
            "Completeness",
            "Schema",
            "Audit",
            "Duplicate Check",
            "Reporting Accuracy",
        }:
            return "Yes"
        if test_type in {"Security/Data Privacy", "File Validation", "XML/XSD Validation", "Batch Control"}:
            return "Partial"
        return "Partial"

    def _traceability(self, requirement: RequirementContext, test_type: str) -> str:
        fields = self._field_list(requirement)
        return (
            f"Maps to {requirement.requirement_id}; workflow/table: {requirement.workflow}; "
            f"validation type: {test_type}; fields/keys: {fields}."
        )

    def _requirement_id(self, requirement: str) -> str:
        match = REQ_ID_RE.search(requirement)
        return match.group(0).upper() if match else "REQ-UNSPECIFIED"

    def _workflow(self, requirement: str, tables: list[str], source: str) -> str:
        if tables:
            return tables[0]
        app_match = re.search(r"\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){1,5}\s+(?:Engine|Workflow|Pipeline|Job|Process))\b", requirement)
        if app_match:
            return app_match.group(1)
        workflow_match = re.search(r"\bworkflow\s+([A-Z0-9_/-]+)", requirement, re.I)
        if workflow_match:
            return workflow_match.group(1).upper()
        file_match = re.search(r"\b(?:file|feed)\s+([A-Z0-9_.-]+\.(?:csv|dat|xml|txt|json))", requirement, re.I)
        if file_match:
            return file_match.group(1)
        source_name = Path(source).name.lower()
        if "ctre" in source_name:
            return "Customer Transaction Reconciliation Engine (CTRE)"
        if "account" in requirement.lower() and "balance" in requirement.lower():
            return "ACCOUNT_BALANCE"
        return "Workflow/Table not specified"

    def _key_fields(self, requirement: RequirementContext) -> str:
        preferred = [field for field in requirement.fields if field.endswith(("_ID", "_DATE", "_KEY"))]
        keys = preferred or [field for field in ["BUSINESS_DATE", "RUN_ID", "ACCOUNT_ID", "CUSTOMER_ID", "TRANSACTION_ID"] if field in requirement.text]
        return ", ".join(self._unique(keys)[:5]) if keys else "business key(s), RUN_ID and BUSINESS_DATE"

    def _field_list(self, requirement: RequirementContext) -> str:
        if requirement.fields:
            return ", ".join(requirement.fields)
        if requirement.tables:
            return ", ".join(requirement.tables)
        return "requirement-specific fields and business keys"

    def _case_prefix(self, test_type: str) -> str:
        mapping = {
            "Data Reconciliation": "REC",
            "Completeness": "COMP",
            "Data Accuracy": "ACC",
            "Boundary": "BND",
            "Negative": "NEG",
            "Security/Data Privacy": "PII",
            "Batch Control": "BCTRL",
            "Audit": "AUD",
            "Lineage": "LIN",
            "File Validation": "FILE",
            "XML/XSD Validation": "XML",
            "Duplicate Check": "DUP",
            "Schema": "SCH",
            "Data Governance": "GOV",
            "Reference Integrity": "REF",
            "Data Quality Gate": "DQ",
            "Reporting": "RPT",
            "Reporting Accuracy": "RPT",
            "Operational Control": "CTRL",
            "Compliance": "COMP",
        }
        return mapping.get(test_type, "GEN")

    def _dedupe_scenarios(self, scenarios: list[dict[str, str]]) -> list[dict[str, str]]:
        seen: set[tuple[str, str]] = set()
        deduped: list[dict[str, str]] = []
        for scenario in scenarios:
            key = (scenario["type"], scenario["coverage"])
            if key not in seen:
                seen.add(key)
                deduped.append(scenario)
        return deduped

    def _clean_requirement(self, requirement: str) -> str:
        cleaned = re.sub(r"^\s*[-*#\d.)]+", "", requirement).strip()
        marker = re.search(r"\b(?:REQ|AC|FR|NFR|BR|US|MAP|CR)[-_][A-Z0-9-]+:?", cleaned)
        if marker:
            cleaned = cleaned[marker.start() :]
        cleaned = cleaned.rstrip(".")
        return cleaned[:900]

    def _is_heading_or_title(self, sentence: str) -> bool:
        cleaned = sentence.strip()
        if cleaned.startswith("#"):
            return True
        words = cleaned.split()
        if len(words) <= 8 and any(term in cleaned.lower() for term in ("requirement document", "test strategy", "knowledge base", "prompt template")) and not ACTION_RE.search(cleaned):
            return True
        return False

    def _is_document_metadata(self, sentence: str) -> bool:
        lowered = sentence.lower()
        metadata_terms = (
            "application name",
            "business owner",
            "prepared for",
            "version",
            "status approved",
            "dummy baseline",
            "document owner",
            "table of contents",
        )
        if any(term in lowered for term in metadata_terms) and not ACTION_RE.search(sentence):
            return True
        if len(sentence.split()) <= 12 and any(term in lowered for term in ("document", "version", "owner", "status")) and not ACTION_RE.search(sentence):
            return True
        return False

    def _is_training_reference(self, source_name: str) -> bool:
        return any(
            token in source_name
            for token in (
                "prompt_template",
                "knowledge_base",
                "training_examples",
                "context_rules",
                "training_data",
            )
        )

    def _source_extraction_weight(self, source_name: str) -> float:
        if self._is_training_reference(source_name):
            return 0.45
        if "test_strategy" in source_name or "strategy" in source_name:
            return 0.65
        if "requirement" in source_name or "requirements" in source_name:
            return 1.35
        return 1.0

    def _unique(self, values: list[str], *, preserve_case: bool = False) -> list[str]:
        seen: set[str] = set()
        unique_values: list[str] = []
        for value in values:
            normalized = value.upper()
            if normalized not in seen:
                seen.add(normalized)
                unique_values.append(value if preserve_case else normalized)
        return unique_values
