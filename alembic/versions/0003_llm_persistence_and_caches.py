"""llm persistence, seal verifications, budget ledger and two-layer caches"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = '0003'
down_revision = '0002'
branch_labels = None
depends_on = None

JSONB_COMPAT = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), 'postgresql')


def upgrade() -> None:
    # proposals
    op.add_column('proposals', sa.Column('identity_profile', JSONB_COMPAT, nullable=True))
    op.add_column('proposals', sa.Column('identity_profile_hash', sa.String(length=64), nullable=True))
    op.add_column('proposals', sa.Column('raw_caf_text', sa.Text(), nullable=True))
    op.create_index(op.f('ix_proposals_identity_profile_hash'), 'proposals', ['identity_profile_hash'], unique=False)

    # proposal_documents
    op.add_column('proposal_documents', sa.Column('file_sha256', sa.String(length=64), nullable=True))
    op.add_column('proposal_documents', sa.Column('document_tier', sa.SmallInteger(), nullable=True))
    op.add_column('proposal_documents', sa.Column('extraction_version', sa.String(length=30), nullable=True))
    op.add_column('proposal_documents', sa.Column('prompt_version', sa.String(length=30), nullable=True))
    op.add_column('proposal_documents', sa.Column('schema_version', sa.String(length=30), nullable=True))
    op.add_column('proposal_documents', sa.Column('cache_source_document_id', sa.Integer(), nullable=True))
    op.add_column('proposal_documents', sa.Column('cached_identity_profile_hash', sa.String(length=64), nullable=True))
    op.add_column('proposal_documents', sa.Column('completed_pages', JSONB_COMPAT, nullable=True))
    op.add_column('proposal_documents', sa.Column('pending_pages', JSONB_COMPAT, nullable=True))
    op.add_column('proposal_documents', sa.Column('seal_completed_pages', JSONB_COMPAT, nullable=True))
    op.add_column('proposal_documents', sa.Column('seal_pending_pages', JSONB_COMPAT, nullable=True))
    op.add_column('proposal_documents', sa.Column('has_company_seal', sa.Boolean(), nullable=True))
    op.add_column('proposal_documents', sa.Column('has_government_seal', sa.Boolean(), nullable=True))
    op.add_column('proposal_documents', sa.Column('has_handwritten_signature', sa.Boolean(), nullable=True))
    op.add_column('proposal_documents', sa.Column('has_digital_signature', sa.Boolean(), nullable=True))
    op.add_column('proposal_documents', sa.Column('has_pdf_sig_field', sa.Boolean(), nullable=True))
    op.add_column('proposal_documents', sa.Column('seal_page_number', sa.Integer(), nullable=True))
    op.add_column('proposal_documents', sa.Column('seal_text', sa.Text(), nullable=True))
    op.add_column('proposal_documents', sa.Column('seal_matches_company', sa.Boolean(), nullable=True))
    op.add_column('proposal_documents', sa.Column('seal_signatory_name', sa.String(length=300), nullable=True))
    op.add_column('proposal_documents', sa.Column('seal_signatory_designation', sa.String(length=200), nullable=True))
    op.add_column('proposal_documents', sa.Column('seal_signed_date', sa.String(length=40), nullable=True))
    op.add_column('proposal_documents', sa.Column('seal_confidence', sa.Double(), nullable=True))
    op.add_column('proposal_documents', sa.Column('seal_evidence', sa.Text(), nullable=True))
    op.add_column('proposal_documents', sa.Column('llm_extraction_status', sa.String(length=30), nullable=True))
    op.create_index(op.f('ix_proposal_documents_file_sha256'), 'proposal_documents', ['file_sha256'], unique=False)
    op.create_index(op.f('ix_proposal_documents_llm_extraction_status'), 'proposal_documents', ['llm_extraction_status'], unique=False)
    with op.batch_alter_table('proposal_documents') as batch_op:
        batch_op.create_foreign_key(
            'fk_proposal_documents_cache_source_document_id',
            'proposal_documents',
            ['cache_source_document_id'],
            ['id'],
            ondelete='SET NULL',
        )

    # extracted_contacts
    with op.batch_alter_table('extracted_contacts') as batch_op:
        batch_op.alter_column(
            'extraction_method',
            existing_type=sa.String(length=10),
            type_=sa.String(length=20),
            existing_nullable=False,
        )
        batch_op.add_column(sa.Column('initial_reading_value', sa.String(length=60), nullable=True))
        batch_op.add_column(sa.Column('high_dpi_reading_value', sa.String(length=60), nullable=True))
        batch_op.add_column(sa.Column('readings_agree', sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column('document_sub_section', sa.String(length=200), nullable=True))
        batch_op.add_column(sa.Column('evidence_verified', sa.Boolean(), nullable=True))

    # contact_associations (safe defaults so existing legacy rows remain needs_review)
    op.add_column(
        'contact_associations',
        sa.Column('validity_status', sa.String(length=30), nullable=False, server_default='needs_review'),
    )
    op.add_column('contact_associations', sa.Column('matched_identity_name', sa.String(length=300), nullable=True))
    op.add_column('contact_associations', sa.Column('document_sub_section', sa.String(length=200), nullable=True))
    op.add_column(
        'contact_associations',
        sa.Column('is_document_sealed', sa.Boolean(), nullable=False, server_default=sa.text('false')),
    )
    op.add_column('contact_associations', sa.Column('seal_page_number', sa.Integer(), nullable=True))
    op.add_column('contact_associations', sa.Column('relation_to_proposal', sa.String(length=40), nullable=True))
    op.add_column(
        'contact_associations',
        sa.Column('co_applicant_confirmed', sa.Boolean(), nullable=False, server_default=sa.text('false')),
    )
    op.add_column('contact_associations', sa.Column('name_match_score', sa.Double(), nullable=True))
    op.add_column('contact_associations', sa.Column('org_match_score', sa.Double(), nullable=True))
    op.add_column('contact_associations', sa.Column('decision_reasons', JSONB_COMPAT, nullable=True))
    op.add_column('contact_associations', sa.Column('decision_notes', JSONB_COMPAT, nullable=True))
    op.add_column('contact_associations', sa.Column('llm_model', sa.String(length=80), nullable=True))
    op.add_column('contact_associations', sa.Column('llm_reasoning', sa.Text(), nullable=True))
    op.create_index(op.f('ix_contact_associations_validity_status'), 'contact_associations', ['validity_status'], unique=False)
    op.create_index(op.f('ix_contact_associations_is_document_sealed'), 'contact_associations', ['is_document_sealed'], unique=False)
    op.create_index(op.f('ix_contact_associations_relation_to_proposal'), 'contact_associations', ['relation_to_proposal'], unique=False)

    # document_seal_verifications
    op.create_table(
        'document_seal_verifications',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('document_id', sa.Integer(), nullable=False),
        sa.Column('page_number', sa.Integer(), nullable=False),
        sa.Column('sub_section_id', sa.String(length=60), nullable=True),
        sa.Column('has_company_seal', sa.Boolean(), nullable=False, server_default=sa.text('false')),
        sa.Column('has_government_seal', sa.Boolean(), nullable=False, server_default=sa.text('false')),
        sa.Column('has_handwritten_signature', sa.Boolean(), nullable=False, server_default=sa.text('false')),
        sa.Column('has_digital_signature', sa.Boolean(), nullable=False, server_default=sa.text('false')),
        sa.Column('has_pdf_sig_field_hint', sa.Boolean(), nullable=False, server_default=sa.text('false')),
        sa.Column('seal_text', sa.Text(), nullable=True),
        sa.Column('seal_matches_company', sa.Boolean(), nullable=False, server_default=sa.text('false')),
        sa.Column('org_match_verified', sa.Boolean(), nullable=False, server_default=sa.text('false')),
        sa.Column('matched_organisation', sa.String(length=500), nullable=True),
        sa.Column('signatory_name', sa.String(length=300), nullable=True),
        sa.Column('signatory_designation', sa.String(length=200), nullable=True),
        sa.Column('signed_date', sa.String(length=40), nullable=True),
        sa.Column('confidence', sa.Double(), nullable=False),
        sa.Column('visual_evidence', sa.Text(), nullable=False),
        sa.Column('disclaimer', sa.Text(), nullable=False),
        sa.Column('llm_model', sa.String(length=80), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['document_id'], ['proposal_documents.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('document_id', 'page_number'),
    )
    op.create_index(op.f('ix_document_seal_verifications_document_id'), 'document_seal_verifications', ['document_id'], unique=False)
    op.create_index(op.f('ix_document_seal_verifications_sub_section_id'), 'document_seal_verifications', ['sub_section_id'], unique=False)

    # llm_usage_logs
    op.create_table(
        'llm_usage_logs',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('reservation_id', sa.String(length=64), nullable=False),
        sa.Column('proposal_id', sa.Integer(), nullable=False),
        sa.Column('document_id', sa.Integer(), nullable=True),
        sa.Column('processing_stage', sa.String(length=30), nullable=False),
        sa.Column('model', sa.String(length=80), nullable=False),
        sa.Column('status', sa.String(length=20), nullable=False),
        sa.Column('reserved_cost_usd', sa.Double(), nullable=False),
        sa.Column('input_tokens', sa.Integer(), nullable=True),
        sa.Column('cached_input_tokens', sa.Integer(), nullable=True),
        sa.Column('output_tokens', sa.Integer(), nullable=True),
        sa.Column('estimated_cost_usd', sa.Double(), nullable=True),
        sa.Column('reason', sa.String(length=120), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.CheckConstraint("status IN ('reserved', 'committed', 'released', 'uncertain')", name='ck_llm_usage_logs_status'),
        sa.ForeignKeyConstraint(['document_id'], ['proposal_documents.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['proposal_id'], ['proposals.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('reservation_id'),
    )
    op.create_index(op.f('ix_llm_usage_logs_proposal_id'), 'llm_usage_logs', ['proposal_id'], unique=False)
    op.create_index(op.f('ix_llm_usage_logs_document_id'), 'llm_usage_logs', ['document_id'], unique=False)
    op.create_index(op.f('ix_llm_usage_logs_processing_stage'), 'llm_usage_logs', ['processing_stage'], unique=False)
    op.create_index(op.f('ix_llm_usage_logs_status'), 'llm_usage_logs', ['status'], unique=False)
    op.create_index('ix_llm_usage_logs_proposal_status', 'llm_usage_logs', ['proposal_id', 'status'], unique=False)

    # document_cache_entries (Layer A)
    op.create_table(
        'document_cache_entries',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('cache_key_digest', sa.String(length=64), nullable=False),
        sa.Column('file_sha256', sa.String(length=64), nullable=False),
        sa.Column('extraction_version', sa.String(length=30), nullable=False),
        sa.Column('prompt_version', sa.String(length=30), nullable=False),
        sa.Column('schema_version', sa.String(length=30), nullable=False),
        sa.Column('text_model', sa.String(length=80), nullable=False),
        sa.Column('vision_model', sa.String(length=80), nullable=False),
        sa.Column('source_proposal_id', sa.Integer(), nullable=True),
        sa.Column('source_document_id', sa.Integer(), nullable=True),
        sa.Column('payload', JSONB_COMPAT, nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['source_document_id'], ['proposal_documents.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['source_proposal_id'], ['proposals.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('cache_key_digest'),
    )
    op.create_index(op.f('ix_document_cache_entries_file_sha256'), 'document_cache_entries', ['file_sha256'], unique=False)

    # association_cache_entries (Layer B)
    op.create_table(
        'association_cache_entries',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('cache_key_digest', sa.String(length=64), nullable=False),
        sa.Column('document_cache_id', sa.Integer(), nullable=False),
        sa.Column('identity_profile_hash', sa.String(length=64), nullable=False),
        sa.Column('source_proposal_id', sa.Integer(), nullable=True),
        sa.Column('source_document_id', sa.Integer(), nullable=True),
        sa.Column('payload', JSONB_COMPAT, nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(['document_cache_id'], ['document_cache_entries.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['source_document_id'], ['proposal_documents.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['source_proposal_id'], ['proposals.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('cache_key_digest'),
    )
    op.create_index(op.f('ix_association_cache_entries_document_cache_id'), 'association_cache_entries', ['document_cache_id'], unique=False)
    op.create_index(op.f('ix_association_cache_entries_identity_profile_hash'), 'association_cache_entries', ['identity_profile_hash'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_association_cache_entries_identity_profile_hash'), table_name='association_cache_entries')
    op.drop_index(op.f('ix_association_cache_entries_document_cache_id'), table_name='association_cache_entries')
    op.drop_table('association_cache_entries')

    op.drop_index(op.f('ix_document_cache_entries_file_sha256'), table_name='document_cache_entries')
    op.drop_table('document_cache_entries')

    op.drop_index('ix_llm_usage_logs_proposal_status', table_name='llm_usage_logs')
    op.drop_index(op.f('ix_llm_usage_logs_status'), table_name='llm_usage_logs')
    op.drop_index(op.f('ix_llm_usage_logs_processing_stage'), table_name='llm_usage_logs')
    op.drop_index(op.f('ix_llm_usage_logs_document_id'), table_name='llm_usage_logs')
    op.drop_index(op.f('ix_llm_usage_logs_proposal_id'), table_name='llm_usage_logs')
    op.drop_table('llm_usage_logs')

    op.drop_index(op.f('ix_document_seal_verifications_sub_section_id'), table_name='document_seal_verifications')
    op.drop_index(op.f('ix_document_seal_verifications_document_id'), table_name='document_seal_verifications')
    op.drop_table('document_seal_verifications')

    op.drop_index(op.f('ix_contact_associations_relation_to_proposal'), table_name='contact_associations')
    op.drop_index(op.f('ix_contact_associations_is_document_sealed'), table_name='contact_associations')
    op.drop_index(op.f('ix_contact_associations_validity_status'), table_name='contact_associations')
    for col in (
        'llm_reasoning', 'llm_model', 'decision_notes', 'decision_reasons',
        'org_match_score', 'name_match_score', 'co_applicant_confirmed',
        'relation_to_proposal', 'seal_page_number', 'is_document_sealed',
        'document_sub_section', 'matched_identity_name', 'validity_status',
    ):
        op.drop_column('contact_associations', col)

    with op.batch_alter_table('extracted_contacts') as batch_op:
        for col in (
            'evidence_verified', 'document_sub_section', 'readings_agree',
            'high_dpi_reading_value', 'initial_reading_value',
        ):
            batch_op.drop_column(col)
        batch_op.alter_column(
            'extraction_method',
            existing_type=sa.String(length=20),
            type_=sa.String(length=10),
            existing_nullable=False,
        )

    with op.batch_alter_table('proposal_documents') as batch_op:
        batch_op.drop_constraint('fk_proposal_documents_cache_source_document_id', type_='foreignkey')
    op.drop_index(op.f('ix_proposal_documents_llm_extraction_status'), table_name='proposal_documents')
    op.drop_index(op.f('ix_proposal_documents_file_sha256'), table_name='proposal_documents')
    for col in (
        'llm_extraction_status', 'seal_evidence', 'seal_confidence', 'seal_signed_date',
        'seal_signatory_designation', 'seal_signatory_name', 'seal_matches_company',
        'seal_text', 'seal_page_number', 'has_pdf_sig_field', 'has_digital_signature',
        'has_handwritten_signature', 'has_government_seal', 'has_company_seal',
        'seal_pending_pages', 'seal_completed_pages', 'pending_pages', 'completed_pages',
        'cached_identity_profile_hash', 'cache_source_document_id', 'schema_version',
        'prompt_version', 'extraction_version', 'document_tier', 'file_sha256',
    ):
        op.drop_column('proposal_documents', col)

    op.drop_index(op.f('ix_proposals_identity_profile_hash'), table_name='proposals')
    op.drop_column('proposals', 'raw_caf_text')
    op.drop_column('proposals', 'identity_profile_hash')
    op.drop_column('proposals', 'identity_profile')
