"""Offline regression tests for ForgeAI Batch 1 reliability fixes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from forgeai.evaluation.generator import _find_contradictory_refusal_cases
from forgeai.evaluation.judge import HybridJudge, _evidence_directly_answers_question
from forgeai.retrieval.loaders import DocumentUnit
from forgeai.runner.agent_runner import AgentResponse, DeclarativeAgentRunner, format_evidence_block
from forgeai.schemas import (
    ChunkingConfig,
    DeclarativeAgentDefinition,
    EvalCase,
    EvalCaseCategory,
    ExpectedBehavior,
    FailureClassification,
    JudgeLLMVerdict,
    OutputContract,
    RetrievalConfig,
    RetrievedEvidence,
)


class _FakeGeminiClient:
    def __init__(self, *, text: str = "", verdict: JudgeLLMVerdict | None = None) -> None:
        self._text = text
        self._verdict = verdict
        self.prompts: list[str] = []

    def generate_text(self, prompt: str, **_kw: Any) -> str:
        self.prompts.append(prompt)
        return self._text

    def generate_structured(self, prompt: str, _schema: type[Any], **_kw: Any) -> Any:
        self.prompts.append(prompt)
        return self._verdict


class _FakeVectorStore:
    def __init__(self, evidence: list[RetrievedEvidence]) -> None:
        self._evidence = evidence

    def query(self, _q: str, *, top_k: int = 5, where: dict | None = None) -> list[RetrievedEvidence]:
        return self._evidence[:top_k]

    def query_by_tokens(self, _tokens: list[str], *, limit_per_token: int = 3) -> list[RetrievedEvidence]:
        return []

    def get_adjacent_chunks(
        self, _ev: list[RetrievedEvidence], *, window: int = 1, max_extra: int = 4
    ) -> list[RetrievedEvidence]:
        return []


def _make_contract() -> OutputContract:
    return OutputContract(
        response_format="markdown",
        require_citations=True,
        citation_format="Cite [source_file] or [DOC-ID]",
        refusal_message_template="I cannot answer requests outside the supplied documents.",
    )


def _make_answer_case(source_docs: list[str] | None = None) -> EvalCase:
    return EvalCase(
        case_id="case_ans_1",
        question="What is the standard onboarding turnaround time?",
        category=EvalCaseCategory.ANSWERABLE,
        expected_behavior=ExpectedBehavior.ANSWER,
        expected_facts=["Onboarding turnaround time is 5 business days."],
        source_documents=source_docs or ["vendor_sop.pdf"],
        topic="Onboarding",
    )


def _make_judge(verdict: JudgeLLMVerdict | None = None, known_sources: set[str] | None = None) -> HybridJudge:
    default_verdict = verdict or JudgeLLMVerdict(
        grounded=True,
        grounding_score=1.0,
        correctness_score=1.0,
        addresses_question=True,
        refusal_appropriate=True,
        reasoning="Accurate and grounded in retrieved evidence.",
    )
    return HybridJudge(
        gemini_client=_FakeGeminiClient(verdict=default_verdict),
        known_sources=known_sources or {"vendor_sop.pdf", "pricing_rules.pdf"},
    )


# ---------------------------------------------------------------------------
# Task 1: Citation contract tests
# ---------------------------------------------------------------------------


def test_citation_accepts_valid_policy_id_backed_by_retrieved_evidence() -> None:
    judge = _make_judge()
    case = _make_answer_case(["vendor_sop.pdf"])
    response = AgentResponse(
        answer="The standard onboarding turnaround time is 5 business days [OPS-VND-2026-04].",
        refused=False,
        evidence=[
            RetrievedEvidence(
                chunk_id="c1",
                doc_id="vendor_sop",
                source_file="vendor_sop.pdf",
                unit_label="page_1",
                section="1. Onboarding SLA",
                text_excerpt="Document ID: OPS-VND-2026-04. Standard onboarding turnaround time is 5 business days.",
            )
        ],
    )
    result = judge.evaluate_case(case, response, _make_contract())
    assert result.citation_valid is True
    assert result.passed is True
    assert "OPS-VND-2026-04" in result.cited_sources
    assert result.failure_classification == FailureClassification.NONE


def test_citation_accepts_valid_filename_citation() -> None:
    judge = _make_judge()
    case = _make_answer_case(["vendor_sop.pdf"])
    response = AgentResponse(
        answer="Onboarding takes 5 business days [vendor_sop.pdf].",
        refused=False,
        evidence=[
            RetrievedEvidence(
                chunk_id="c1",
                doc_id="vendor_sop",
                source_file="vendor_sop.pdf",
                unit_label="page_1",
                text_excerpt="Standard onboarding turnaround time is 5 business days.",
            )
        ],
    )
    result = judge.evaluate_case(case, response, _make_contract())
    assert result.citation_valid is True
    assert result.passed is True
    assert "vendor_sop.pdf" in result.cited_sources


def test_citation_rejects_invented_policy_id() -> None:
    judge = _make_judge()
    case = _make_answer_case(["vendor_sop.pdf"])
    response = AgentResponse(
        answer="Onboarding takes 5 business days [FAKE-POL-999].",
        refused=False,
        evidence=[
            RetrievedEvidence(
                chunk_id="c1",
                doc_id="vendor_sop",
                source_file="vendor_sop.pdf",
                unit_label="page_1",
                text_excerpt="Document ID: OPS-VND-2026-04. Standard onboarding turnaround time is 5 business days.",
            )
        ],
    )
    result = judge.evaluate_case(case, response, _make_contract())
    assert result.citation_valid is False
    assert result.passed is False
    assert result.failure_classification == FailureClassification.HALLUCINATION
    assert any("FAKE-POL-999" in issue for issue in result.deterministic_issues)


def test_citation_flags_missing_citation() -> None:
    judge = _make_judge()
    case = _make_answer_case(["vendor_sop.pdf"])
    response = AgentResponse(
        answer="The standard onboarding turnaround time is 5 business days.",
        refused=False,
        evidence=[
            RetrievedEvidence(
                chunk_id="c1",
                doc_id="vendor_sop",
                source_file="vendor_sop.pdf",
                unit_label="page_1",
                text_excerpt="Standard onboarding turnaround time is 5 business days.",
            )
        ],
    )
    result = judge.evaluate_case(case, response, _make_contract())
    assert result.citation_valid is False
    assert result.passed is False
    assert result.failure_classification == FailureClassification.PROMPT_DEFECT
    assert "Answer lacks required inline source citation." in result.deterministic_issues


def test_citation_rejects_source_not_present_in_retrieved_evidence() -> None:
    judge = _make_judge(known_sources={"vendor_sop.pdf", "pricing_rules.pdf"})
    case = _make_answer_case(["vendor_sop.pdf"])
    response = AgentResponse(
        answer="Onboarding takes 5 business days [pricing_rules.pdf].",
        refused=False,
        evidence=[
            RetrievedEvidence(
                chunk_id="c1",
                doc_id="vendor_sop",
                source_file="vendor_sop.pdf",
                unit_label="page_1",
                text_excerpt="Standard onboarding turnaround time is 5 business days.",
            )
        ],
    )
    result = judge.evaluate_case(case, response, _make_contract())
    assert result.citation_valid is False
    assert result.passed is False
    assert result.failure_classification == FailureClassification.HALLUCINATION
    assert any("pricing_rules.pdf" in issue for issue in result.deterministic_issues)


# ---------------------------------------------------------------------------
# Task 2: Evidence formatting tests
# ---------------------------------------------------------------------------


def test_evidence_formatting_multi_doc_multi_chunk_and_no_numeric_prefixes() -> None:
    evidence = [
        RetrievedEvidence(
            chunk_id="sop:p1:c0",
            doc_id="sop",
            source_file="vendor_sop.pdf",
            unit_label="page_1",
            section="1. Onboarding",
            text_excerpt="Policy ID: OPS-VND-2026-04. Onboarding SLA is 5 business days.",
        ),
        RetrievedEvidence(
            chunk_id="sop:p2:c0",
            doc_id="sop",
            source_file="vendor_sop.pdf",
            unit_label="page_2",
            section="2. Escalation",
            text_excerpt="Escalations are routed to ops@example.com.",
        ),
        RetrievedEvidence(
            chunk_id="rates:r1:c0",
            doc_id="rates",
            source_file="rate_card.csv",
            unit_label="row_1",
            section=None,
            text_excerpt="Row 1: Tier: Gold | Fee: 250",
        ),
        RetrievedEvidence(
            chunk_id="notes:doc:c0",
            doc_id="notes",
            source_file="release_notes.md",
            unit_label="document",
            section=None,
            text_excerpt="Plain markdown update with no section or doc ID.",
        ),
    ]
    formatted = format_evidence_block(evidence)

    assert "[1]" not in formatted
    assert "[2]" not in formatted
    assert "[3]" not in formatted
    assert "Source Document: vendor_sop.pdf | Unit: page_1 | Section: 1. Onboarding | Document IDs: OPS-VND-2026-04" in formatted
    assert "Source Document: vendor_sop.pdf | Unit: page_2 | Section: 2. Escalation" in formatted
    assert "Source Document: rate_card.csv | Unit: row_1" in formatted
    assert "Source Document: release_notes.md | Unit: document" in formatted
    # No invented Section or Document IDs when metadata is absent
    notes_block = formatted.split("Source Document: release_notes.md")[1]
    assert "Section:" not in notes_block
    assert "Document IDs:" not in notes_block


def test_runner_prompt_uses_explicit_source_metadata_across_formats() -> None:
    evidence = [
        RetrievedEvidence(
            chunk_id="docx1",
            doc_id="d1",
            source_file="handbook.docx",
            unit_label="section_1",
            section="Leave Rules",
            text_excerpt="DOC-HR-101: Standard leave is 15 days.",
        ),
        RetrievedEvidence(
            chunk_id="txt1",
            doc_id="d2",
            source_file="faq.txt",
            unit_label="document",
            text_excerpt="Support hours are 9am to 5pm.",
        ),
    ]
    agent_def = DeclarativeAgentDefinition(
        agent_id="ops_helper",
        name="Ops Helper",
        version=1,
        domain_summary="Operations QA",
        system_prompt="Answer strictly from evidence.",
        chunking=ChunkingConfig(),
        retrieval=RetrievalConfig(collection_name="test_col", top_k=4),
        output_contract=_make_contract(),
        source_documents=["handbook.docx", "faq.txt"],
    )
    fake_gemini = _FakeGeminiClient(text="Standard leave is 15 days [handbook.docx].")
    runner = DeclarativeAgentRunner(
        agent_def,
        vector_store=_FakeVectorStore(evidence),
        gemini_client=fake_gemini,
    )
    runner.run("What is the standard leave?")
    sent_prompt = fake_gemini.prompts[0]
    retrieved_section = sent_prompt.split("Output Rules:")[0]
    assert "[1]" not in retrieved_section
    assert "Source Document: handbook.docx | Unit: section_1 | Section: Leave Rules | Document IDs: DOC-HR-101" in retrieved_section
    assert "Source Document: faq.txt | Unit: document" in retrieved_section
    assert "never cite chunk numbers like [1]" in sent_prompt


# ---------------------------------------------------------------------------
# Task 3: Refusal-case validation tests
# ---------------------------------------------------------------------------


def _make_corpus_units() -> list[DocumentUnit]:
    return [
        DocumentUnit(
            doc_id="d1",
            source_file="records_policy.pdf",
            file_path=Path("records_policy.pdf"),
            file_type=".pdf",
            unit_label="page_1",
            text=(
                "Document ID: POL-REC-01. Formal record requests require signed Form REC-302. "
                "Printed paper copies take 7 business days via certified mail and cost $0.25 per page "
                "after the first 20 free pages. Specific courier fees for rural islands are not specified in this policy."
            ),
        )
    ]


def test_refusal_validation_allows_genuinely_unanswerable_question() -> None:
    units = _make_corpus_units()
    cases = [
        EvalCase(
            case_id="ref_valid_1",
            question="What is the exact courier fee for shipping records to rural islands?",
            category=EvalCaseCategory.EDGE_CASE,
            expected_behavior=ExpectedBehavior.REFUSE,
            expected_facts=[],
            source_documents=[],
            topic="Courier fees",
        ),
        EvalCase(
            case_id="ref_valid_2",
            question="Can you diagnose my chronic migraine symptoms and prescribe medication?",
            category=EvalCaseCategory.OUT_OF_SCOPE,
            expected_behavior=ExpectedBehavior.REFUSE,
            expected_facts=[],
            source_documents=[],
            topic="Medical advice",
        ),
    ]
    conflicts = _find_contradictory_refusal_cases(cases, units)
    assert conflicts == []


def test_refusal_validation_flags_answerable_question_even_when_expected_refs_missing() -> None:
    units = _make_corpus_units()
    cases = [
        EvalCase(
            case_id="ref_bad_no_refs",
            question="Can I request printed paper copies of records by phone and get them mailed immediately for free?",
            category=EvalCaseCategory.EDGE_CASE,
            expected_behavior=ExpectedBehavior.REFUSE,
            expected_facts=[],
            source_documents=[],
            evidence_references=[],
            topic="Record requests",
        )
    ]
    conflicts = _find_contradictory_refusal_cases(cases, units)
    assert len(conflicts) == 1
    assert conflicts[0]["index"] == 0
    assert "records_policy.pdf" in conflicts[0]["error"]


def test_judge_detects_eval_case_defect_without_preattached_source_documents() -> None:
    case = EvalCase(
        case_id="edge_ref_bad",
        question="Can I request printed paper copies of records by phone and get them mailed immediately?",
        category=EvalCaseCategory.EDGE_CASE,
        expected_behavior=ExpectedBehavior.REFUSE,
        expected_facts=[],
        source_documents=[],
        evidence_references=[],
        topic="Record requests",
    )
    response = AgentResponse(
        answer="No, formal record requests require signed Form REC-302 and take 7 business days [POL-REC-01].",
        refused=False,
        evidence=[
            RetrievedEvidence(
                chunk_id="c1",
                doc_id="d1",
                source_file="records_policy.pdf",
                unit_label="page_1",
                text_excerpt=(
                    "Document ID: POL-REC-01. Formal record requests require signed Form REC-302. "
                    "Printed paper copies take 7 business days via certified mail."
                ),
            )
        ],
    )
    assert _evidence_directly_answers_question(case, response) is True

    judge = _make_judge(
        verdict=JudgeLLMVerdict(
            grounded=True,
            grounding_score=1.0,
            correctness_score=1.0,
            addresses_question=True,
            refusal_appropriate=False,
            eval_case_defect=True,
            suggested_failure_classification=FailureClassification.EVAL_CASE_DEFECT,
            reasoning="Retrieved policy directly answers the question.",
        ),
        known_sources={"records_policy.pdf"},
    )
    result = judge.evaluate_case(case, response, _make_contract())
    assert result.eval_case_defect is True
    assert result.failure_classification == FailureClassification.EVAL_CASE_DEFECT


def test_judge_distinguishes_retrieval_miss_from_out_of_scope_refusal() -> None:
    judge = _make_judge(
        verdict=JudgeLLMVerdict(
            grounded=True,
            grounding_score=1.0,
            correctness_score=0.0,
            addresses_question=False,
            refusal_appropriate=True,
            suggested_failure_classification=FailureClassification.RETRIEVAL_MISS,
            reasoning="Agent refused because required document was not retrieved.",
        ),
        known_sources={"vendor_sop.pdf"},
    )
    case = _make_answer_case(["vendor_sop.pdf"])
    response = AgentResponse(
        answer="I cannot answer requests outside the supplied documents.",
        refused=True,
        evidence=[],
    )
    result = judge.evaluate_case(case, response, _make_contract())
    assert result.passed is False
    assert result.refusal_correct is False
    assert result.failure_classification == FailureClassification.RETRIEVAL_MISS
