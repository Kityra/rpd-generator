"""Track original files uploaded for a profession."""

import sqlalchemy as sa
from alembic import op

revision = "0007_source_uploads"
down_revision = "0006_profession_boundaries"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "source_uploads",
        sa.Column(
            "profession_id",
            sa.String(36),
            sa.ForeignKey("professions.id"),
            primary_key=True,
        ),
        sa.Column("digest", sa.String(64), primary_key=True),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("ready", sa.Boolean(), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("source_uploads")
