# ForgeAI — The Agent That Builds Agents

[![Live App](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-FF4B4B?style=flat-square&logo=streamlit)](https://agent-forgeai.streamlit.app/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![Gemini](https://img.shields.io/badge/LLM-Gemini%203.5%20Flash%20Lite-4285F4?style=flat-square&logo=google&logoColor=white)](.env.example)

**Live Application:** [https://agent-forgeai.streamlit.app/](https://agent-forgeai.streamlit.app/)

---

## About

**ForgeAI** is a domain-independent, document-grounded agent factory designed to turn raw business briefs and internal document corpora (`.pdf`, `.docx`, `.csv`, `.txt`, `.md`) into verified, citation-backed AI assistants—without domain-specific hardcoding.

Instead of shipping unverified prompts, ForgeAI enforces an end-to-end engineering pipeline:
- **Intake & Groundability:** Clarifies ambiguous briefs and verifies that user requirements are actually supported by the uploaded documents before building.
- **Declarative Synthesis:** Generates a versioned agent blueprint with strict `OutputContract` rules, thresholded ChromaDB retrieval, CSV fallback lookup, and deterministic `calculate_math` execution.
- **Reproducible Evaluation & Bounded Optimization:** Builds a SHA-256 locked evaluation suite (`>= 20` cases), grades responses with a hybrid deterministic + LLM judge, and runs up to 3 Critic–Optimizer iterations with cross-suite and regression guards.
- **Audit-Grade Reporting:** Exports full JSON artifacts and PDF evaluation reports (see [`results/`](results/)).

---

## Demo Video

[![Watch Demo Video](https://img.shields.io/badge/Watch%20Demo-Google%20Drive-4285F4?style=flat-square&logo=googledrive&logoColor=white)](https://drive.google.com/file/d/1VNPXaGvPMyFGCtNnoRS6KRDw8XjHLP4q/view?usp=drive_link)

- **Walkthrough Video:** [Watch the ForgeAI End-to-End Demo](https://drive.google.com/file/d/1VNPXaGvPMyFGCtNnoRS6KRDw8XjHLP4q/view?usp=drive_link)

---

## System Architecture

```mermaid
flowchart TD
    A["Business Brief + Document Corpus (.pdf, .docx, .csv, .txt, .md)"] --> B["Document Ingestion & Chunking\n(PyPDF, DOCX tables, CSV row units, MD/TXT)"]
    B --> C["Local Embeddings & Isolated Vector Store\n(all-MiniLM-L6-v2 + per-run ChromaDB)"]
    A --> D["Requirements Intake\n(<= 5 clarifying questions + unattended policy)"]
    D --> E{"Groundability Guard\n(Evidence gaps vs. unsupported tasks)"}
    E -- "Unsupported & unapproved" --> R["Report Generation\n(FactoryRunReport + PDF/JSON)"]
    E -- "Supported or approved gaps" --> F["Declarative Agent Generator\n(Prompt, Retrieval Config, OutputContract, ToolRegistry)"]
    F --> G["Evaluation Suite Generator\n(>= 20 cases, duplicate & fabricated-source checks, SHA-256 lock)"]
    G --> H["Agent Runner + Hybrid Judge\n(Thresholded RAG, CSV fallback, deterministic calculate_math, citations)"]
    H --> I{"Critic–Optimizer\n(Max 3 iters, cross-suite & partial-run guards)"}
    I -- "Actionable defect & iter < 3" --> F
    I -- "Target met, no improvement, or iter == 3" --> R
```

### Core Reliability Guarantees

1. **Citation & Evidence Integrity:** Consistent `[source_file | unit]` citation formatting across agent generation, runtime evidence blocks, and hybrid judge validation, with non-ambiguous chunk numbering.
2. **Retrieval & Deterministic Tooling:** Enforced `retrieval.score_threshold` filtering over vector distances, CSV exact-match and fallback row retrieval, structured DOCX table extraction, and deterministic `calculate_math` execution for `[[CALC: ...]]` expressions.
3. **Grounding & Conflict Handling:** Runtime detection of cross-document numeric/version conflicts, explicit partial-answer vs. out-of-scope refusal rules, and untrusted-document prompt-injection boundaries.
4. **Reproducible Evaluation & Bounded Optimization:** Immutable `eval_suite_sha256` fingerprints, `applicable_metrics` distinguishing empty categories from `0%`, `partial_evaluation` / cross-suite rejection, and checkpointed stage recovery (`run_state.json`).

---

## Technology Stack

| Layer | Implementation |
| --- | --- |
| **LLM Provider** | Google Gemini via `google-genai` (`gemini-3.5-flash-lite`) |
| **Workflow Orchestration** | LangGraph `StateGraph` with checkpointing & bounded 0–3 optimization loop |
| **Vector Store & Embeddings** | ChromaDB (per-run isolated collections) + local `SentenceTransformer` (`all-MiniLM-L6-v2`) |
| **Document Parsing** | `pypdf` (PDF), `python-docx` / XML table extraction (DOCX), `csv` (CSV), UTF-8 (TXT/MD) |
| **Validation & Schemas** | Pydantic v2 & `pydantic-settings` |
| **UI & CLI** | Streamlit ([app.py](app.py)) & CLI (`python -m forgeai.cli`) |
| **Testing** | Pytest (offline deterministic suite + isolated `@pytest.mark.live_gemini` check) |

---

## Repository Structure

```text
forgeai/
├── app.py                     # Streamlit web interface (live at agent-forgeai.streamlit.app)
├── pyproject.toml             # Package metadata, dependencies, and pytest configuration
├── .streamlit/config.toml     # Streamlit theme configuration
├── src/forgeai/
│   ├── config.py              # Settings & hosting secret loader (.env / st.secrets)
│   ├── llm/                   # GeminiClient wrapper & telemetry
│   ├── intake/                # Brief intake interview & groundability guard
│   ├── retrieval/             # Loaders (PDF/DOCX/CSV/TXT/MD), chunking, embeddings, ChromaDB, uploads
│   ├── generator/             # DeclarativeAgentDefinition & OutputContract synthesis
│   ├── runner/                # DeclarativeAgentRunner, conflict detection, deterministic math
│   ├── tools/                 # Least-privilege ToolRegistry (retrieve_documents, inspect_csv_records, calculate_math)
│   ├── evaluation/            # EvalGenerator, HybridJudge, scorecard metrics, persistence, PDF reports
│   ├── optimization/          # CriticOptimizer & SHA-256 suite integrity checks
│   └── workflow/              # LangGraph orchestration, checkpoints, and run protection
├── tests/                     # Offline regression & multi-domain integration tests
├── results/                   # Directory for evaluation reports and benchmark outputs
├── demos/                     # Synthetic demo briefs and corpora
└── artifacts/                 # Persisted demo artifacts and audits
```

---

## Quick Start (Local Setup)

1. **Create and activate a virtual environment (Python 3.11+):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```

2. **Configure environment variables:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Set your API key in `.env` (`.env` is gitignored and never committed):
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   EMBEDDING_MODEL=all-MiniLM-L6-v2
   CHROMA_PERSIST_DIR=.forgeai/chroma
   ARTIFACTS_DIR=artifacts/runs
   ```

3. **Launch the Streamlit App:**
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```

4. **Run the Factory CLI on a Brief & Document Folder:**
   ```powershell
   .\.venv\Scripts\python.exe -m forgeai.cli run `
     --brief path\to\brief.txt `
     --docs path\to\documents_folder `
     --out artifacts\runs\my_run `
     --unattended-policy proceed_with_assumptions `
     --max-iterations 3 `
     --min-eval-cases 20
   ```

---

## Testing & Verification

- **Offline Deterministic Suite** (no live Gemini calls or token spend):
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -q
  ```
  Latest verified offline run: **138 passed, 1 skipped** (`tests/test_live_gemini.py` skipped unless `FORGEAI_RUN_LIVE_TESTS=1`).

- **Explicit Live Gemini Connectivity Test:**
  ```powershell
  $env:FORGEAI_RUN_LIVE_TESTS="1"; .\.venv\Scripts\python.exe -m pytest -m live_gemini -v
  ```

---

## Results & Demos

- **Evaluation Reports:** See [`results/`](results/) for stored evaluation reports and exported summaries.
- **Synthetic Demo Corpora:**
  - `demos/hr_policy/` (HR policy assistant)
  - `demos/ship_spares/` (Ship spares & supplier catalogue assistant)
  - Synthetic data notice: [`demos/SYNTHETIC_DATA_NOTICE.md`](demos/SYNTHETIC_DATA_NOTICE.md)
