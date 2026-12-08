import logging
from sqlalchemy.orm import Session

from src.db.models import ChatAuditLog, UserFeedback

logger = logging.getLogger("fintune_ai")


class AuditRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def log_chat(
        self,
        *,
        request_id: str,
        model_id: str,
        model_version: str,
        backend: str,
        question: str,
        context: str | None,
        answer: str,
        cache_hit: bool,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        latency_ms: float,
    ) -> ChatAuditLog:
        record = ChatAuditLog(
            request_id=request_id,
            model_id=model_id,
            model_version=model_version,
            backend=backend,
            question=question,
            context=context,
            answer=answer,
            cache_hit=cache_hit,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
        )
        self.session.add(record)
        self.session.commit()
        self.session.refresh(record)
        return record

    def add_feedback(
        self,
        *,
        request_id: str,
        rating: int,
        comment: str | None = None,
    ) -> UserFeedback:
        fb = UserFeedback(
            request_id=request_id,
            rating=rating,
            comment=comment,
        )
        self.session.add(fb)
        self.session.commit()
        self.session.refresh(fb)
        return fb

    def count_logs(self) -> int:
        return int(self.session.query(ChatAuditLog).count())
