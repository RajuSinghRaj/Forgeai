"""Offline regression tests for ForgeAI Batch 2 reliability improvements."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path
from typing import Any

import pytest

from forgeai.retrieval.chunker import DocumentChunk
from forgeai.retrieval.loaders import load_document_folder
from forgeai.retrieval.vector_store import ChromaVectorStore
from forgeai.runner.agent_runner import DeclarativeAgentRunner
from forgeai.schemas import (
    ChunkingConfig,
    DeclarativeAgentDefinition,
    OutputContract,
    RetrievalConfig,
    RetrievedEvidence,
    ToolSelection,
)
from forgeai.tools import build_default_registry


class _KeywordVectorEmbedder:
    """Deterministic embedder aligning orthogonal vectors by domain keyword."""

    @property
    def model_name(self) -> str:
        return "deterministic-keyword-embedder"

    @staticmethod
    def _embed(text: str) -> list[float]:
        low = text.lower()
        # 4 orthogonal axes
        v0 = 1.0 if "onboarding" in low or "turnaround" in low else 0.0
        v1 = 1.0 if "warranty" in low or "defect" in low else 0.0
        v2 = 1.0 if "invoice" in low or "billing" in low else 0.0
        v3 = 0.25  # small shared baseline so non-matching vectors have partial cosine similarity
        vec = [v0, v1, v2, v3]
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class _FakeGeminiClient:
    def __init__(self, reply: str = "Answer [doc.pdf].") -> None:
        self._reply = reply
        self.prompts: list[str] = []

    def generate_text(self, prompt: str, **_kw: Any) -> str:
        self.prompts.append(prompt)
        return self._reply


class _StubVectorStore:
    def __init__(self, hits: list[RetrievedEvidence]) -> None:
        self._hits = hits

    def query(
        self,
        _query: str,
        *,
        top_k: int = 5,
        where: dict | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedEvidence]:
        out: list[RetrievedEvidence] = []
        for ev in self._hits[:top_k]:
            sim = ev.similarity if ev.similarity is not None else (
                (1.0 - ev.distance) if ev.distance is not None else None
            )
            if score_threshold is not None and sim is not None and sim < score_threshold:
                continue
            out.append(ev)
        return out

    def query_by_tokens(self, _tokens: list[str], *, limit_per_token: int = 3) -> list[RetrievedEvidence]:
        return []

    def get_adjacent_chunks(
        self, _ev: list[RetrievedEvidence], *, window: int = 1, max_extra: int = 4
    ) -> list[RetrievedEvidence]:
        return []


def _make_agent(
    *,
    score_threshold: float | None = None,
    top_k: int = 5,
    tools: list[ToolSelection] | None = None,
    source_documents: list[str] | None = None,
) -> DeclarativeAgentDefinition:
    return DeclarativeAgentDefinition(
        agent_id="batch2_agent",
        name="Batch2 Agent",
        version=1,
        domain_summary="General operations assistant.",
        system_prompt="Answer strictly from supplied documents.",
        chunking=ChunkingConfig(),
        retrieval=RetrievalConfig(
            collection_name="batch2_col",
            top_k=top_k,
            score_threshold=score_threshold,
        ),
        tools=tools or [ToolSelection(name="retrieve_documents", purpose="Retrieve docs")],
        output_contract=OutputContract(
            response_format="markdown",
            require_citations=True,
            citation_format="[source_file]",
        ),
        source_documents=source_documents or ["doc.pdf"],
    )


# ---------------------------------------------------------------------------
# Task 1: Retrieval score_threshold enforcement tests
# ---------------------------------------------------------------------------


def test_chroma_query_enforces_cosine_score_threshold_and_boundary() -> None:
    store = ChromaVectorStore(
        collection_name="test_thresh_col",
        persist_dir=None,
        embedding_provider=_KeywordVectorEmbedder(),
        reset=True,
    )
    chunks = [
        DocumentChunk(
            chunk_id="c_exact",
            doc_id="d1",
            source_file="sop.pdf",
            file_type=".pdf",
            unit_label="page_1",
            chunk_index=0,
            text="Onboarding turnaround is 5 business days.",
            metadata={"doc_id": "d1", "source_file": "sop.pdf", "unit_label": "page_1"},
        ),
        DocumentChunk(
            chunk_id="c_other",
            doc_id="d2",
            source_file="billing.pdf",
            file_type=".pdf",
            unit_label="page_1",
            chunk_index=0,
            text="Invoice billing cycles close on the 30th.",
            metadata={"doc_id": "d2", "source_file": "billing.pdf", "unit_label": "page_1"},
        ),
    ]
    store.index_chunks(chunks)

    # Without threshold: both chunks returned
    all_hits = store.query("onboarding turnaround", top_k=5, score_threshold=None)
    assert len(all_hits) == 2
    exact_hit = next(h for h in all_hits if h.chunk_id == "c_exact")
    other_hit = next(h for h in all_hits if h.chunk_id == "c_other")
    assert exact_hit.similarity is not None and other_hit.similarity is not None
    assert exact_hit.similarity > 0.99
    assert other_hit.similarity < 0.25

    # Above vs below threshold
    filtered = store.query("onboarding turnaround", top_k=5, score_threshold=0.8)
    assert [h.chunk_id for h in filtered] == ["c_exact"]

    # Boundary condition: exact match similarity >= 0.99 passes 0.99, threshold=1.0 may drop float rounding or keep >=1.0
    boundary_sim = round(exact_hit.similarity - 1e-4, 6)
    boundary_hits = store.query("onboarding turnaround", top_k=5, score_threshold=boundary_sim)
    assert [h.chunk_id for h in boundary_hits] == ["c_exact"]

    # All below threshold -> empty results (never silently ignored)
    empty_hits = store.query("warranty defect", top_k=5, score_threshold=0.9)
    assert empty_hits == []

    # Registry retrieve_documents path enforces score_threshold too
    reg = build_default_registry(vector_store=store)
    reg_hits = reg.execute("retrieve_documents", query="onboarding turnaround", top_k=5, score_threshold=0.8)
    assert len(reg_hits) == 1
    assert reg_hits[0]["chunk_id"] == "c_exact"


def test_runner_enforces_score_threshold_and_records_diagnostics() -> None:
    hits = [
        RetrievedEvidence(
            chunk_id="high",
            doc_id="d1",
            source_file="doc.pdf",
            unit_label="page_1",
            text_excerpt="High similarity chunk.",
            distance=0.10,  # similarity = 0.90
        ),
        RetrievedEvidence(
            chunk_id="boundary",
            doc_id="d1",
            source_file="doc.pdf",
            unit_label="page_2",
            text_excerpt="Boundary similarity chunk.",
            distance=0.40,  # similarity = 0.60
        ),
        RetrievedEvidence(
            chunk_id="low",
            doc_id="d2",
            source_file="other.pdf",
            unit_label="page_1",
            text_excerpt="Low similarity chunk.",
            distance=0.85,  # similarity = 0.15
        ),
    ]
    agent = _make_agent(score_threshold=0.60, top_k=5)
    # Test with a store that returns raw hits without filtering so Runner enforces threshold & counts drops
    class _UnfilteredStore:
        def query(self, _q: str, *, top_k: int = 5, where: dict | None = None) -> list[RetrievedEvidence]:
            return hits[:top_k]

    runner_raw = DeclarativeAgentRunner(
        agent,
        vector_store=_UnfilteredStore(),
        gemini_client=_FakeGeminiClient("Answer [doc.pdf]."),
    )
    resp_raw = runner_raw.run("Tell me about doc")
    assert [ev.chunk_id for ev in resp_raw.evidence] == ["high", "boundary"]
    assert resp_raw.retrieval_diagnostics["score_threshold"] == 0.60
    assert resp_raw.retrieval_diagnostics["raw_semantic_hits"] == 3
    assert resp_raw.retrieval_diagnostics["dropped_below_threshold"] == 1
    assert resp_raw.retrieval_diagnostics["filtered_semantic_hits"] == 2

    # Also test with a threshold-aware store
    runner = DeclarativeAgentRunner(
        agent,
        vector_store=_StubVectorStore(hits),
        gemini_client=_FakeGeminiClient("Answer [doc.pdf]."),
    )
    resp = runner.run("Tell me about doc")
    assert [ev.chunk_id for ev in resp.evidence] == ["high", "boundary"]
    assert resp.retrieval_diagnostics["score_threshold"] == 0.60
    assert resp.retrieval_diagnostics["filtered_semantic_hits"] == 2


# ---------------------------------------------------------------------------
# Task 2: Deterministic calculate_math tests
# ---------------------------------------------------------------------------


def test_calculate_math_operations_precedence_decimals_and_errors() -> None:
    reg = build_default_registry()

    assert reg.execute("calculate_math", expression="15 + 25")["result"] == 40.0
    assert reg.execute("calculate_math", expression="100 - 37.5")["result"] == 62.5
    assert reg.execute("calculate_math", expression="12 * 4")["result"] == 48.0
    assert reg.execute("calculate_math", expression="45 / 4")["result"] == 11.25
    assert reg.execute("calculate_math", expression="2 + 3 * 4")["result"] == 14.0
    assert reg.execute("calculate_math", expression="(2 + 3) * 4")["result"] == 20.0
    assert reg.execute("calculate_math", expression="round(125.50 * 0.15, 2)")["result"] == 18.82
    assert reg.execute("calculate_math", expression="round(12.3456, 2)")["result"] == 12.35

    with pytest.raises(ValueError, match="Division by zero"):
        reg.execute("calculate_math", expression="50 / 0")
    with pytest.raises(ValueError, match="Division by zero"):
        reg.execute("calculate_math", expression="50 % (3 - 3)")
    with pytest.raises(ValueError):
        reg.execute("calculate_math", expression="2 + * 3")
    with pytest.raises(ValueError):
        reg.execute("calculate_math", expression="")
    with pytest.raises(ValueError):
        reg.execute("calculate_math", expression="True + 1")
    with pytest.raises(ValueError):
        reg.execute("calculate_math", expression="__import__('os').system('echo pwned')")
    with pytest.raises(ValueError):
        reg.execute("calculate_math", expression="open('secret.txt').read()")


def test_runner_executes_calculate_math_deterministically() -> None:
    agent = _make_agent(
        tools=[
            ToolSelection(name="retrieve_documents", purpose="Retrieve docs"),
            ToolSelection(name="calculate_math", purpose="Compute totals deterministically"),
        ]
    )
    fake_gemini = _FakeGeminiClient(
        reply="The discounted fee is $[[CALC: (120 + 30) * 0.8]] [doc.pdf]."
    )
    runner = DeclarativeAgentRunner(
        agent,
        vector_store=_StubVectorStore(
            [
                RetrievedEvidence(
                    chunk_id="c1",
                    doc_id="d1",
                    source_file="doc.pdf",
                    unit_label="page_1",
                    text_excerpt="Base fee is $120, add-on is $30, discount is 20%.",
                    distance=0.1,
                )
            ]
        ),
        gemini_client=fake_gemini,
    )
    resp = runner.run("What is (120 + 30) * 0.8?")
    assert "calculate_math" in resp.tools_used
    assert "$120" in resp.answer
    assert "[[CALC:" not in resp.answer
    assert any(tr["ok"] and tr["result"] == 120.0 for tr in resp.tool_results)


# ---------------------------------------------------------------------------
# Task 3: Improved CSV retrieval despite competing PDF chunks
# ---------------------------------------------------------------------------


def test_csv_retrieval_succeeds_even_when_pdf_chunks_dominate_semantic_topk(tmp_path: Path) -> None:
    csv_path = tmp_path / "orders.csv"
    csv_path.write_text(
        "Order ID,Customer,Region,Status,Amount\n"
        "ORD-101,Acme Logistics,North,Shipped,450.00\n"
        "ORD-102,Beacon Retail,South,Pending,820.00\n",
        encoding="utf-8",
    )
    # Semantic top-k is completely saturated by competing PDF chunks (0 CSV hits, no stem match for 'orders')
    competing_pdfs = [
        RetrievedEvidence(
            chunk_id=f"pdf_{i}",
            doc_id="policy",
            source_file="shipping_policy.pdf",
            unit_label=f"page_{i}",
            text_excerpt=f"Shipping policy clause {i}.",
            distance=0.15,
        )
        for i in range(1, 5)
    ]
    agent = _make_agent(
        top_k=4,
        tools=[
            ToolSelection(name="retrieve_documents", purpose="Search docs"),
            ToolSelection(name="inspect_csv_records", purpose="Inspect CSV records"),
        ],
        source_documents=["shipping_policy.pdf", "orders.csv"],
    )
    reg = build_default_registry(documents_dir=tmp_path)
    runner = DeclarativeAgentRunner(
        agent,
        vector_store=_StubVectorStore(competing_pdfs),
        gemini_client=_FakeGeminiClient("Beacon Retail order is Pending [orders.csv]."),
        tool_registry=reg,
        documents_dir=tmp_path,
    )
    resp = runner.run("What is the status for Beacon Retail?")
    assert "inspect_csv_records" in resp.tools_used
    csv_hits = [ev for ev in resp.evidence if ev.source_file == "orders.csv"]
    assert len(csv_hits) == 1
    assert "Beacon Retail" in csv_hits[0].text_excerpt
    assert "Pending" in csv_hits[0].text_excerpt


# ---------------------------------------------------------------------------
# Task 4: Preserve DOCX table structure
# ---------------------------------------------------------------------------


def test_docx_loader_preserves_table_headers_and_row_relationships(tmp_path: Path) -> None:
    docx_path = tmp_path / "service_tiers.docx"
    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>Service Tier Schedule</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Plan Tier</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Monthly Fee</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Support SLA</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Starter</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>$49</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>24 hours</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Enterprise</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>$299</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>1 hour</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
    with zipfile.ZipFile(docx_path, "w") as zf:
        zf.writestr("word/document.xml", document_xml)

    docs, units = load_document_folder(tmp_path)
    assert len(docs) == 1
    assert len(units) == 1
    text = units[0].text
    assert "Service Tier Schedule" in text
    assert "Table Columns: Plan Tier | Monthly Fee | Support SLA" in text
    assert "Row 1: Plan Tier: Starter | Monthly Fee: $49 | Support SLA: 24 hours" in text
    assert "Row 2: Plan Tier: Enterprise | Monthly Fee: $299 | Support SLA: 1 hour" in text
