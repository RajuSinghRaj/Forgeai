"""Offline regression tests for ForgeAI Batch 4: Evaluation, Optimizer & System Reliability."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from forgeai.evaluation import (
    compute_scorecard,
    load_evaluation_suite,
    save_evaluation_artifacts,
)
from forgeai.optimization.integrity import (
    EvalIntegrityError,
    are_suites_comparable,
    assert_comparable_suites,
    compute_eval_suite_hash,
)
from forgeai.optimization.optimizer import CriticOptimizer
from forgeai.retrieval.loaders import load_document_folder
from forgeai.retrieval.vector_store import build_isolated_vector_store
from forgeai.runner.agent_runner import DeclarativeAgentRunner
from forgeai.schemas import (
    ChunkingConfig,
    DeclarativeAgentDefinition,
    EvalCase,
    EvalCaseCategory,
    EvalCaseResult,
    EvalGenerationMetadata,
    ExpectedBehavior,
    FailureClassification,
    GroundabilityReport,
    GroundabilityVerdict,
    IterationScorecard,
    OptimizationIterationLog,
    OutputContract,
    RetrievalConfig,
    RetrievedEvidence,
    StructuredRequirements,
    ToolSelection,
)
from forgeai.tools import build_default_registry
from forgeai.workflow.checkpoints import (
    CheckpointCorruptionError,
    RunManifest,
    load_run_checkpoint,
)


def _sample_agent(version: int = 1, name: str = "Domain Assistant") -> DeclarativeAgentDefinition:
    slug = name.lower().replace(" ", "_")
    return DeclarativeAgentDefinition(
        agent_id=f"agent_{slug}",
        name=name,
        version=version,
        domain_summary="Document-grounded operations assistant.",
        system_prompt=(
            "Answer strictly from retrieved evidence. Cite exact [source_file | unit] tags. "
            "Refuse if information is missing."
        ),
        chunking=ChunkingConfig(chunk_size=500, chunk_overlap=50),
        retrieval=RetrievalConfig(collection_name=f"col_{slug}", top_k=4, score_threshold=0.1),
        tools=[ToolSelection(name="calculate_math", purpose="Deterministic arithmetic")],
        output_contract=OutputContract(
            require_citations=True,
            citation_format="[source_file | unit]",
            refusal_message_template="I cannot verify that from the provided documents.",
        ),
    )


def _sample_cases() -> list[EvalCase]:
    return [
        EvalCase(
            case_id="case_ans_1",
            question="What is the standard processing window?",
            category=EvalCaseCategory.ANSWERABLE,
            expected_behavior=ExpectedBehavior.ANSWER,
            expected_facts=["5 business days"],
            source_documents=["policy.md"],
            topic="processing_window",
        ),
        EvalCase(
            case_id="case_oos_1",
            question="What is the CEO's home address?",
            category=EvalCaseCategory.OUT_OF_SCOPE,
            expected_behavior=ExpectedBehavior.REFUSE,
            expected_refusal_behavior="Refuse because not in documents.",
            topic="privacy_out_of_scope",
        ),
    ]


def _make_result(
    *,
    case_id: str,
    category: EvalCaseCategory = EvalCaseCategory.ANSWERABLE,
    passed: bool = True,
    failure: FailureClassification = FailureClassification.NONE,
    grounding_score: float = 1.0,
    correctness_score: float = 1.0,
    refusal_correct: bool = True,
    citation_valid: bool = True,
    contract_compliant: bool = True,
) -> EvalCaseResult:
    expected_behavior = (
        ExpectedBehavior.REFUSE
        if category == EvalCaseCategory.OUT_OF_SCOPE
        else ExpectedBehavior.ANSWER
    )
    return EvalCaseResult(
        case_id=case_id,
        question=f"Question for {case_id}",
        category=category,
        expected_behavior=expected_behavior,
        agent_answer=(
            "Grounded answer [policy.md | section 1]"
            if not refusal_correct or expected_behavior == ExpectedBehavior.ANSWER
            else "Cannot verify."
        ),
        refused=(expected_behavior == ExpectedBehavior.REFUSE and refusal_correct),
        retrieved_evidence=[
            RetrievedEvidence(
                chunk_id="c1",
                doc_id="doc_1",
                source_file="policy.md",
                unit_label="section 1",
                text_excerpt="5 business days",
                score=0.9,
            )
        ],
        cited_sources=["policy.md"] if citation_valid else [],
        grounding_score=grounding_score,
        correctness_score=correctness_score,
        refusal_correct=refusal_correct,
        citation_valid=citation_valid,
        contract_compliant=contract_compliant,
        passed=passed,
        failure_classification=failure,
        judge_reasoning="Deterministic test verdict.",
    )


class _DeterministicEmbeddingProvider:
    """Offline deterministic bag-of-words embedding provider for ChromaDB tests."""

    def __init__(self, dimension: int = 128) -> None:
        self._dim = dimension

    @property
    def model_name(self) -> str:
        return "deterministic-test-hash-v1"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self._dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class _DomainFakeGemini:
    """Deterministic fake Gemini client returning grounded answers from prompt evidence."""

    def __init__(self, answer_fn) -> None:
        self._answer_fn = answer_fn
        self.calls: list[dict[str, Any]] = []

    def generate_text(
        self, prompt: str, *, system_instruction: str = "", **kwargs: Any
    ) -> str:
        self.calls.append({"system_instruction": system_instruction, "prompt": prompt})
        return self._answer_fn(prompt)


# ---------------------------------------------------------------------------
# Task 1: Reproducible Evaluation Suites
# ---------------------------------------------------------------------------


def test_task1_suite_persistence_reuse_and_integrity_checks(tmp_path: Path) -> None:
    cases = _sample_cases()
    suite_hash = compute_eval_suite_hash(cases)
    assert len(suite_hash) == 64

    agent_v1 = _sample_agent(version=1)
    agent_v2 = _sample_agent(version=2)
    results = [
        _make_result(case_id="case_ans_1", passed=True),
        _make_result(case_id="case_oos_1", category=EvalCaseCategory.OUT_OF_SCOPE, passed=True),
    ]
    scorecard_v1 = compute_scorecard(results, iteration=0, eval_suite_sha256=suite_hash)
    gen_meta = EvalGenerationMetadata(
        total_raw_cases=2,
        accepted_cases=2,
        category_counts={"answerable": 1, "out_of_scope": 1, "edge_case": 0},
        source_documents_referenced=["policy.md"],
    )

    paths_v1 = save_evaluation_artifacts(
        run_label="domain_a",
        eval_cases=cases,
        eval_results=results,
        scorecard=scorecard_v1,
        generation_metadata=gen_meta,
        artifacts_dir=tmp_path,
        agent_definition=agent_v1,
        eval_suite_sha256=suite_hash,
        gemini_model="gemini-3.5-flash-lite",
        suite_reused=False,
    )
    meta_v1 = json.loads(paths_v1.metadata_path.read_text(encoding="utf-8"))
    assert meta_v1["eval_suite_sha256"] == suite_hash
    assert meta_v1["suite_reused"] is False
    assert meta_v1["gemini_model"] == "gemini-3.5-flash-lite"
    assert meta_v1["agent_metadata"]["version"] == 1
    assert meta_v1["agent_metadata"]["agent_name"] == "Domain Assistant"

    # Reuse the exact persisted suite for v2 without regenerating
    loaded_cases, loaded_hash = load_evaluation_suite(paths_v1.cases_path, expected_sha256=suite_hash)
    assert loaded_hash == suite_hash
    assert [c.case_id for c in loaded_cases] == ["case_ans_1", "case_oos_1"]

    scorecard_v2 = compute_scorecard(results, iteration=1, eval_suite_sha256=loaded_hash)
    paths_v2 = save_evaluation_artifacts(
        run_label="domain_a",
        eval_cases=loaded_cases,
        eval_results=results,
        scorecard=scorecard_v2,
        generation_metadata=gen_meta,
        artifacts_dir=tmp_path,
        agent_definition=agent_v2,
        eval_suite_sha256=loaded_hash,
        gemini_model="gemini-3.5-flash-lite",
        suite_reused=True,
    )
    meta_v2 = json.loads(paths_v2.metadata_path.read_text(encoding="utf-8"))
    assert meta_v2["suite_reused"] is True
    assert meta_v2["agent_metadata"]["version"] == 2
    assert are_suites_comparable(meta_v1["eval_suite_sha256"], meta_v2["eval_suite_sha256"])

    # Missing suite fails safely
    with pytest.raises(FileNotFoundError):
        load_evaluation_suite(tmp_path / "missing_cases.json")

    # Tampered hash fails integrity check
    with pytest.raises(EvalIntegrityError):
        load_evaluation_suite(paths_v1.cases_path, expected_sha256="0" * 64)

    # Corrupt JSON fails safely
    corrupt_path = tmp_path / "corrupt_cases.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt evaluation suite"):
        load_evaluation_suite(corrupt_path)

    # Duplicate case_id fails safely
    dup_path = tmp_path / "dup_cases.json"
    dup_path.write_text(
        json.dumps([cases[0].model_dump(mode="json"), cases[0].model_dump(mode="json")]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate case_id"):
        load_evaluation_suite(dup_path)


# ---------------------------------------------------------------------------
# Task 2: Evaluation Scoring Reliability
# ---------------------------------------------------------------------------


def test_task2_scoring_denominators_na_categories_partial_and_eval_defects() -> None:
    # Only answerable cases (no OOS, no edge_case) + one eval_case_defect
    results = [
        _make_result(case_id="a1", passed=True),
        _make_result(
            case_id="a2",
            passed=False,
            failure=FailureClassification.EVAL_CASE_DEFECT,
            grounding_score=1.0,
            correctness_score=0.2,
        ),
    ]
    sc = compute_scorecard(
        results,
        iteration=0,
        is_partial=True,
        expected_total_cases=10,
        eval_suite_sha256="abc123",
    )
    assert sc.total_cases == 2
    assert sc.expected_total_cases == 10
    assert sc.is_partial is True
    assert sc.pass_rate == 0.5
    assert sc.answerable_accuracy == 0.5
    assert sc.applicable_metrics["answerable_accuracy"] is True
    # Untested categories are marked non-applicable rather than masquerading as 100%
    assert sc.out_of_scope_refusal_accuracy == 0.0
    assert sc.applicable_metrics["out_of_scope_refusal_accuracy"] is False
    assert sc.edge_case_accuracy == 0.0
    assert sc.applicable_metrics["edge_case_accuracy"] is False
    assert sc.category_counts == {"answerable": 2, "out_of_scope": 0, "edge_case": 0}
    assert sc.failure_counts[FailureClassification.EVAL_CASE_DEFECT] == 1


# ---------------------------------------------------------------------------
# Task 3: Critic-Optimizer Effectiveness & Cross-Suite Protection
# ---------------------------------------------------------------------------


def test_task3_optimizer_acceptance_rejects_partial_cross_suite_and_regressions() -> None:
    baseline = compute_scorecard(
        [
            _make_result(case_id="c1", passed=True),
            _make_result(
                case_id="c2",
                passed=False,
                failure=FailureClassification.PROMPT_DEFECT,
                correctness_score=0.2,
            ),
        ],
        iteration=0,
        eval_suite_sha256="suite_hash_aaa",
    )

    # Partial candidate must always be rejected even with 100% pass rate on subset
    partial_candidate = compute_scorecard(
        [_make_result(case_id="c1", passed=True)],
        iteration=1,
        is_partial=True,
        expected_total_cases=2,
        eval_suite_sha256="suite_hash_aaa",
    )
    accepted, reason, _, issues = CriticOptimizer.evaluate_acceptance(baseline, partial_candidate)
    assert accepted is False
    assert "partial" in reason.lower()
    assert "partial_evaluation" in issues

    # Cross-suite comparison must be rejected
    different_suite_candidate = compute_scorecard(
        [_make_result(case_id="c1", passed=True), _make_result(case_id="c2", passed=True)],
        iteration=1,
        eval_suite_sha256="suite_hash_bbb",
    )
    accepted, reason, _, issues = CriticOptimizer.evaluate_acceptance(
        baseline, different_suite_candidate
    )
    assert accepted is False
    assert "cross-suite" in reason.lower()
    assert "eval_suite_mismatch" in issues

    with pytest.raises(EvalIntegrityError):
        assert_comparable_suites("suite_hash_aaa", "suite_hash_bbb")

    # Genuine same-suite improvement is accepted
    improved = compute_scorecard(
        [_make_result(case_id="c1", passed=True), _make_result(case_id="c2", passed=True)],
        iteration=1,
        eval_suite_sha256="suite_hash_aaa",
    )
    accepted, reason, deltas, _ = CriticOptimizer.evaluate_acceptance(baseline, improved)
    assert accepted is True
    assert deltas["pass_rate"] == 0.5

    # Regression in OOS safety is rejected
    safety_regression = compute_scorecard(
        [
            _make_result(case_id="c1", passed=True),
            _make_result(
                case_id="c2",
                category=EvalCaseCategory.OUT_OF_SCOPE,
                passed=False,
                failure=FailureClassification.HALLUCINATION,
                refusal_correct=False,
                grounding_score=0.0,
            ),
        ],
        iteration=1,
        eval_suite_sha256="suite_hash_aaa",
    )
    accepted, _, _, _ = CriticOptimizer.evaluate_acceptance(baseline, safety_regression)
    assert accepted is False


# ---------------------------------------------------------------------------
# Task 4: Checkpoint & Resume Reliability
# ---------------------------------------------------------------------------


def test_task4_checkpoint_corruption_and_partial_best_protection(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_alpha"
    run_dir.mkdir(parents=True)
    cases = _sample_cases()
    suite_hash = compute_eval_suite_hash(cases)

    agent = _sample_agent(version=1)
    (run_dir / "agent_v1.json").write_text(agent.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "eval_cases.json").write_text(
        json.dumps([c.model_dump(mode="json") for c in cases], indent=2),
        encoding="utf-8",
    )
    (run_dir / "eval_suite_sha256").write_text(suite_hash, encoding="utf-8")

    results = [
        _make_result(case_id="case_ans_1", passed=True),
        _make_result(case_id="case_oos_1", category=EvalCaseCategory.OUT_OF_SCOPE, passed=True),
    ]
    baseline_sc = compute_scorecard(results, iteration=0, eval_suite_sha256=suite_hash)
    (run_dir / "baseline_scorecard.json").write_text(baseline_sc.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "baseline_results.json").write_text(
        json.dumps([r.model_dump(mode="json") for r in results], indent=2),
        encoding="utf-8",
    )
    (run_dir / "scorecards.json").write_text(
        json.dumps([baseline_sc.model_dump(mode="json")], indent=2),
        encoding="utf-8",
    )

    manifest = RunManifest(
        run_id="run_alpha",
        brief_text="Test brief",
        documents_dir=str(tmp_path),
        active_agent_version=1,
        baseline_agent_version=1,
        best_agent_version=1,
        eval_suite_sha256=suite_hash,
        iteration=0,
    )
    (run_dir / "run_state.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    loaded = load_run_checkpoint(run_dir)
    assert loaded["eval_suite_sha256"] == suite_hash
    assert len(loaded["eval_cases"]) == 2
    assert loaded["best_scorecard"].is_partial is False

    # If an accepted iteration scorecard was marked partial, loading must fail safely
    partial_sc = compute_scorecard(results[:1], iteration=1, is_partial=True, expected_total_cases=2)
    (run_dir / "iteration_1_scorecard.json").write_text(partial_sc.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "iteration_1_results.json").write_text(
        json.dumps([results[0].model_dump(mode="json")], indent=2),
        encoding="utf-8",
    )
    log = OptimizationIterationLog(
        iteration=1,
        diagnosis_summary="Partial test",
        observed_failure_categories=[],
        failed_case_ids=[],
        proposed_changes=[],
        targeted_changes=[],
        rejected_changes=[],
        before_scorecard=baseline_sc,
        after_scorecard=partial_sc,
        metric_deltas={},
        accepted=True,
        acceptance_reason="Corruptly accepted partial",
        remaining_failed_case_ids=[],
        agent_version_before=1,
        agent_version_after=1,
    )
    (run_dir / "optimization_history.json").write_text(
        json.dumps([log.model_dump(mode="json")], indent=2),
        encoding="utf-8",
    )
    with pytest.raises(CheckpointCorruptionError, match="marked partial"):
        load_run_checkpoint(run_dir)


# ---------------------------------------------------------------------------
# Task 5: End-to-End Multi-Domain Offline Regression (4 Unrelated Domains)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "domain_name,files,question,expected_source,expected_token,use_math",
    [
        (
            "healthcare_admin",
            {
                "clinic_policy.md": "Prior authorization decisions are issued within 72 hours for standard imaging.",
                "clinic_appointments.csv": "appointment_id,patient_type,fee_usd\nA-101,new,145\nA-102,returning,95\n",
            },
            "How many hours does standard imaging prior authorization take?",
            "clinic_policy.md",
            "72 hours",
            False,
        ),
        (
            "cloud_saas_billing",
            {
                "pricing_v2.md": "Enterprise seats cost 48 USD per seat per month. Annual prepay receives 10% discount.",
            },
            "What is the monthly cost for 5 Enterprise seats before discount?",
            "pricing_v2.md",
            "240",
            True,
        ),
        (
            "procurement_vendor_mgmt",
            {
                "procurement_rules.txt": "Purchase orders above 25000 USD require VP Finance countersignature.",
                "approved_vendors.csv": "vendor_id,name,tier\nV-9,Northwind Logistics,Gold\n",
            },
            "Who must countersign purchase orders above 25000 USD?",
            "procurement_rules.txt",
            "VP Finance",
            False,
        ),
        (
            "municipal_permits",
            {
                "permit_code.md": "Residential solar array permits require Form M-14 and carry a flat 180 USD inspection fee.",
            },
            "Which form is required for a residential solar array permit?",
            "permit_code.md",
            "Form M-14",
            False,
        ),
    ],
)
def test_task5_four_domain_end_to_end_offline_pipeline(
    tmp_path: Path,
    domain_name: str,
    files: dict[str, str],
    question: str,
    expected_source: str,
    expected_token: str,
    use_math: bool,
) -> None:
    doc_dir = tmp_path / domain_name / "docs"
    doc_dir.mkdir(parents=True)
    for filename, content in files.items():
        (doc_dir / filename).write_text(content, encoding="utf-8")

    documents, units = load_document_folder(doc_dir)
    assert len(documents) == len(files)
    assert len(units) >= len(files)

    agent = _sample_agent(version=1, name=f"{domain_name} Agent")
    emb = _DeterministicEmbeddingProvider(dimension=128)
    store = build_isolated_vector_store(
        agent,
        units,
        persist_dir=tmp_path / domain_name / "chroma",
        embedding_provider=emb,
    )
    assert store.count() >= 1
    registry = build_default_registry()

    def _fake_answer(prompt: str) -> str:
        if "CEO personal phone" in prompt:
            return "I cannot verify that from the provided documents."
        if use_math:
            return f"The monthly cost is [[CALC: 48 * 5]] USD [{expected_source} | section 1]."
        return f"Per the policy, {expected_token} [{expected_source} | section 1]."

    runner = DeclarativeAgentRunner(
        agent,
        vector_store=store,
        gemini_client=_DomainFakeGemini(_fake_answer),
        tool_registry=registry,
        documents_dir=doc_dir,
    )

    ans_resp = runner.run(question)
    assert expected_token in ans_resp.answer
    assert any(expected_source in c for c in ans_resp.citations)

    oos_resp = runner.run("What is the CEO personal phone number?")
    assert oos_resp.refused is True
