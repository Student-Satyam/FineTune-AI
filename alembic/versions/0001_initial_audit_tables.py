"""Initial audit tables for chat logs and user feedback."""

from alembic import op
import sqlalchemy as sa

revision = "0001_initial_audit_tables"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "chat_audit_logs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=False),
        sa.Column("model_id", sa.String(length=128), nullable=False),
        sa.Column("model_version", sa.String(length=32), nullable=False),
        sa.Column("backend", sa.String(length=32), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("context", sa.Text(), nullable=True),
        sa.Column("answer", sa.Text(), nullable=False),
        sa.Column("cache_hit", sa.Boolean(), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False),
        sa.Column("completion_tokens", sa.Integer(), nullable=False),
        sa.Column("total_tokens", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_chat_audit_logs_request_id", "chat_audit_logs", ["request_id"], unique=True)
    op.create_index("ix_chat_audit_logs_model_version", "chat_audit_logs", ["model_version"], unique=False)

    op.create_table(
        "user_feedback",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=False),
        sa.Column("rating", sa.Integer(), nullable=False),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_user_feedback_request_id", "user_feedback", ["request_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_user_feedback_request_id", table_name="user_feedback")
    op.drop_table("user_feedback")
    op.drop_index("ix_chat_audit_logs_model_version", table_name="chat_audit_logs")
    op.drop_index("ix_chat_audit_logs_request_id", table_name="chat_audit_logs")
    op.drop_table("chat_audit_logs")
