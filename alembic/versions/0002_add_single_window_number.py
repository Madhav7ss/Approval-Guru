"""add single_window_number to proposals"""
from alembic import op
import sqlalchemy as sa

revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('proposals', sa.Column('single_window_number', sa.String(length=120), nullable=True))
    op.create_index(op.f('ix_proposals_single_window_number'), 'proposals', ['single_window_number'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_proposals_single_window_number'), table_name='proposals')
    op.drop_column('proposals', 'single_window_number')
