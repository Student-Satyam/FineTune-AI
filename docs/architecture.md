# FinTune AI — System Architecture
- Frontend: Streamlit UI (chat, history, example banking prompts, model info, latency, disclaimer)
- Backend: FastAPI (/health, /ready, /api/v1/model-info, /api/v1/chat, /metrics)
- Model: Qwen2.5-1.5B-Instruct fine-tuned with QLoRA on banking/finance Q&A (no RAG, no vector DB, no LangChain)
- Data & State: PostgreSQL (SQLAlchemy + Alembic), Redis (rate limiting & short-lived cache)
- Observability & Ops: MLflow, Hugging Face Hub, Langfuse, Prometheus, Grafana, Docker, GitHub Actions, Pytest, Ruff, Locust, Trivy
- Deployment Target: Always-on VM (e.g., OCI Always-Free Ampere A1 or compatible Linux host) via Docker Compose + Streamlit Cloud + HF Hub + Langfuse Cloud
