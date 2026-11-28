"""Collision-safe persistence for evaluation sets, results, scorecards, and metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from pydantic import BaseModel

from forgeai.optimization.integrity import compute_eval_suite_hash, verify_eval_suite_integrity
from forgeai.schemas.agent import DeclarativeAgentDefinition
from forgeai.schemas.evaluation import (
    EvalCase,
    EvalCaseResult,
    EvalGenerationMetadata,
    IterationScorecard,
)


class EvaluationArtifactPaths(BaseModel):
    """Paths written for a single evaluation run."""

    cases_path: Path
    results_path: Path
    scorecard_path: Path
    metadata_path: Path


def _slugify(value: str, fallback: str = "eval_run") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", value.strip().lower()).strip("_")
    return cleaned[:48] or fallback


def _next_unique_stem(target_dir: Path, base_stem: str) -> str:
    suffixes = ("_cases.json", "_results.json", "_scorecard.json", "_metadata.json")
    candidate = base_stem
    counter = 1
    while any((target_dir / f"{candidate}{suf}").exists() for suf in suffixes):
        candidate = f"{base_stem}_{counter}"
        counter += 1
    return candidate


def _write_exclusive_json(path: Path, payload: str) -> None:
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)


def save_evaluation_artifacts(
    *,
    run_label: str,
    eval_cases: list[EvalCase],
    eval_results: list[EvalCaseResult],
    scorecard: IterationScorecard,
    generation_metadata: EvalGenerationMetadata | None,
    artifacts_dir: Path | str,
    agent_definition: DeclarativeAgentDefinition | None = None,
    eval_suite_sha256: str | None = None,
    gemini_model: str | None = None,
    suite_reused: bool | None = None,
) -> EvaluationArtifactPaths:
    """Persist evaluation cases, results, scorecard, and metadata without overwriting."""
    target_dir = Path(artifacts_dir) / "evaluations"
    target_dir.mkdir(parents=True, exist_ok=True)

    stem = _next_unique_stem(target_dir, f"{_slugify(run_label)}_iter{scorecard.iteration}")
    cases_path = target_dir / f"{stem}_cases.json"
    results_path = target_dir / f"{stem}_results.json"
    scorecard_path = target_dir / f"{stem}_scorecard.json"
    metadata_path = target_dir / f"{stem}_metadata.json"

    suite_hash = eval_suite_sha256 or (
        compute_eval_suite_hash(eval_cases) if eval_cases else scorecard.eval_suite_sha256
    )

    _write_exclusive_json(
        cases_path,
        json.dumps([c.model_dump(mode="json") for c in eval_cases], indent=2),
    )
    _write_exclusive_json(
        results_path,
        json.dumps([r.model_dump(mode="json") for r in eval_results], indent=2),
    )
    persisted_scorecard = (
        scorecard.model_copy(update={"eval_suite_sha256": suite_hash})
        if suite_hash and not scorecard.eval_suite_sha256
        else scorecard
    )
    _write_exclusive_json(scorecard_path, persisted_scorecard.model_dump_json(indent=2))

    meta_dict: dict[str, Any] = (
        generation_metadata.model_dump(mode="json")
        if generation_metadata is not None
        else {"note": "No generation metadata supplied."}
    )
    meta_dict["eval_suite_sha256"] = suite_hash
    if suite_reused is not None:
        meta_dict["suite_reused"] = suite_reused
    if gemini_model:
        meta_dict["gemini_model"] = gemini_model
    if agent_definition is not None:
        meta_dict["agent_metadata"] = {
            "agent_id": agent_definition.agent_id,
            "agent_name": agent_definition.name,
            "version": agent_definition.version,
            "domain_summary": agent_definition.domain_summary,
            "retrieval": agent_definition.retrieval.model_dump(mode="json"),
            "chunking": agent_definition.chunking.model_dump(mode="json"),
        }
    _write_exclusive_json(metadata_path, json.dumps(meta_dict, indent=2))

    return EvaluationArtifactPaths(
        cases_path=cases_path,
        results_path=results_path,
        scorecard_path=scorecard_path,
        metadata_path=metadata_path,
    )


def load_evaluation_suite(
    cases_path: Path | str,
    *,
    expected_sha256: str | None = None,
) -> tuple[list[EvalCase], str]:
    """Load and validate a persisted evaluation suite, verifying uniqueness and SHA-256."""
    path = Path(cases_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation suite file not found: `{path}`.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupt evaluation suite JSON at `{path}`: {exc}") from exc

    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Evaluation suite at `{path}` must be a non-empty JSON list.")

    cases = [EvalCase.model_validate(item) for item in raw]
    seen_ids: set[str] = set()
    for case in cases:
        if case.case_id in seen_ids:
            raise ValueError(
                f"Duplicate case_id `{case.case_id}` found in evaluation suite `{path}`."
            )
        seen_ids.add(case.case_id)

    actual_hash = compute_eval_suite_hash(cases)
    if expected_sha256 is not None:
        verify_eval_suite_integrity(cases, expected_sha256)
    return cases, actual_hash

