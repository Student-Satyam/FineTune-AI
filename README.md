# FinTune AI — Domain-Specific Banking & Financial LLM Platform
[![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit_Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://finetunemyapp.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

**FinTune AI** is an end-to-end banking and financial Q&A application built around a `Qwen2.5-1.5B-Instruct` + QLoRA (`v1.0.0`) workflow. It answers regulatory capital and liquidity risk questions—covering Basel III concepts such as **Common Equity Tier 1 (CET1)**, **Countercyclical Capital Buffers (CCyB)**, **Liquidity Coverage Ratio (LCR)**, and **Net Stable Funding Ratio (NSFR)**—with per-response telemetry, cache controls, educational guardrails, and user feedback collection.

- **Live Interactive App:** [finetunemyapp.streamlit.app](https://finetunemyapp.streamlit.app/)
- **Source Repository:** [github.com/Student-Satyam/FineTune-AI](https://github.com/Student-Satyam/FineTune-AI)

---

## Architectural Highlights & Engineering Trade-Offs

### 1. Dual-Mode Execution (`FastAPI Backend` + `Standalone Cloud Fallback`)
Public AI demos hosted across split free-tier services frequently suffer from 30–60 second cold-start delays or connection timeouts when backend containers spin down. To ensure **zero cold-start errors** for reviewers testing the live link while maintaining a full production-style backend in code:
- **Connected API Mode:** When `API_BASE_URL` is configured (locally or via Docker Compose), the Streamlit client communicates over REST with the FastAPI service (`src/api/`), backed by SQLAlchemy/Alembic persistence, Redis response caching, and Prometheus metrics.
- **Standalone Embedded Mode:** When no external API endpoint is reachable (as on Streamlit Community Cloud), `src/frontend/app.py` automatically routes requests to an in-process response engine with multi-topic query matching and session-state caching (`st.session_state.standalone_cache`), preserving identical metadata (`model_version`, `latency_ms`, `cache_hit`, token counts) and feedback workflows.

### 2. Core Features
- **Multi-Topic Regulatory Routing:** Handles both single-concept queries and cross-metric comparisons (e.g., comparing capital solvency via CET1 against 30-day liquidity resilience via LCR).
- **Cache-Hit Telemetry & Bypass Control:** Supports deterministic caching for repeated queries alongside a **Bypass Redis Cache** toggle to force fresh evaluation.
- **Observability & Human-in-the-Loop Feedback:** Displays per-turn latency (ms), prompt/completion/total token counts, and `Helpful` / `Needs Work` rating controls tied to unique `request_id` identifiers.
- **Compliance Disclaimer:** Surfaces clear educational-only financial disclaimers across both the application banner and every generated response.

---

## System Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│                     Streamlit Frontend (src/frontend/app.py)         │
│  • Chat UI, Sample Prompts, Optional Context, Max Tokens & Temp      │
│  • Telemetry Bar (Version, Backend, Cache Hit, Latency, Tokens)      │
│  • Feedback Controls (Helpful / Needs Work)                          │
└───────────────────────────────┬──────────────────────────────────────┘
                                │
             ┌──────────────────┴──────────────────┐
             ▼ (API_BASE_URL set)                  ▼ (Cloud / No API URL)
┌─────────────────────────┐           ┌────────────────────────────────┐
│   FastAPI Service       │           │   Standalone Embedded Engine   │
│   (src/api/main.py)     │           │   (In-Process Cloud Fallback)  │
│  • /api/v1/chat         │           │  • Multi-topic Basel III logic │
│  • /api/v1/feedback     │           │  • Session-state cache layer   │
│  • /api/v1/model-info   │           │  • Zero cold-start latency     │
│  • /ready & /metrics    │           └────────────────────────────────┘
└─────┬─────────────┬─────┘
      │             │
      ▼             ▼
┌───────────┐ ┌───────────┐
│ PostgreSQL│ │   Redis   │
│ / SQLite  │ │   Cache   │
│ (Alembic) │ │           │
└───────────┘ └───────────┘
Repository Structure
Plaintext
FineTune-AI/
├── src/
│   ├── api/                 # FastAPI routes, schemas, health/readiness, and metrics
│   ├── frontend/
│   │   └── app.py           # Dual-mode Streamlit UI (FastAPI client + standalone fallback)
│   └── ...                  # Model/inference configuration, database models, and utilities
├── alembic/                 # Database schema migrations
├── tests/                   # Automated pytest suite
├── docker-compose.yml       # Multi-container local stack (API, DB, Redis)
├── requirements.txt         # Python 3.11–3.14 compatible dependencies
└── README.md
Local Setup & Execution
Option A: Run the Standalone UI Locally
Bash
git clone https://github.com/Student-Satyam/FineTune-AI.git
cd FineTune-AI

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

pip install -r requirements.txt
streamlit run src/frontend/app.py
Option B: Run Full Stack (FastAPI + Streamlit)
Start the FastAPI backend:

Bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
In a second terminal, launch Streamlit connected to the local API:

Bash
# Windows PowerShell
$env:API_BASE_URL="http://localhost:8000"
streamlit run src/frontend/app.py
(The sidebar status indicator will automatically switch from Standalone Cloud Mode Active to FastAPI Backend Connected.)

Quality & Testing
Bash
# Run unit and API tests
pytest

# Run linter checks
ruff check .
Disclaimer
This application provides general educational information on banking and financial regulations only. It does not constitute personalized investment, financial, legal, or tax advice.


### What Was Fixed From Your Paste
1. Closed the architecture diagram block with ` ``` ` before **Repository Structure** (otherwise everything after the diagram stayed trapped inside a `<pre>` code block).
2. Wrapped the folder tree and `git clone` instructions in their own separate ` ```text ` and ` ```bash ` blocks with proper section headings (`## Repository Structure`, `## Local Setup & Execution`, `## Quality & Testing`, `## Disclaimer`).
3. Changed `git clone [https://...](https://...)` to plain `git clone [https://github.com/Student-Satyam/FineTune-AI.git](https://github.com/Student-Satyam/FineTune-AI.git)` so users can copy-paste the command directly without syntax errors.

Once you save and commit this to `README.md` on GitHub, click **Preview** (or refresh your repo homepage) to confirm all four boxes render cleanly!
