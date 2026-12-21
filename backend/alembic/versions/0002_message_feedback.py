"""message feedback (thumbs up / down on assistant answers)

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-17 12:00:00
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("messages", sa.Column("feedback", sa.String(length=8), nullable=True))
    op.add_column("messages", sa.Column("feedback_at", sa.DateTime(timezone=True), nullable=True))
    op.create_index(op.f("ix_messages_feedback"), "messages", ["feedback"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_messages_feedback"), table_name="messages")
    op.drop_column("messages", "feedback_at")
    op.drop_column("messages", "feedback")
