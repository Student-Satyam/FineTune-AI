from fastapi.testclient import TestClient
from src.api.main import app


def test_health_and_readiness():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["ready"] is True


def test_model_info_and_chat_flow():
    with TestClient(app) as client:
        info = client.get("/api/v1/model-info")
        assert info.status_code == 200
        assert info.json()["base_model_id"] == "Qwen/Qwen2.5-1.5B-Instruct"

        chat = client.post(
            "/api/v1/chat",
            json={"question": "What is Common Equity Tier 1 (CET1) capital?"},
        )
        assert chat.status_code == 200
        body = chat.json()
        assert "CET1" in body["answer"]
        assert "disclaimer" in body and len(body["disclaimer"]) > 10
        assert body["usage"]["total_tokens"] > 0

        fb = client.post(
            "/api/v1/feedback",
            json={"request_id": body["request_id"], "rating": 1, "comment": "Accurate"},
        )
        assert fb.status_code == 200
        assert fb.json()["status"] == "recorded"


def test_metrics_endpoint():
    with TestClient(app) as client:
        client.get("/health")
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "fintune_http_requests_total" in metrics.text
