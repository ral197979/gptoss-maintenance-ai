"""Add payment gateway tables

Revision ID: 44000001
Revises: 43000001
Create Date: 2025-10-09 10:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '44000001'
down_revision = '43000001'
branch_labels = None
depends_on = None


def upgrade():
    # Create payment_gateways table
    op.create_table('payment_gateways',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('gateway_id', sa.String(50), nullable=False),
        sa.Column('name', sa.String(100), nullable=False),
        sa.Column('region', sa.Enum('NORTH_AMERICA', 'EUROPE', 'ASIA_PACIFIC', 'MIDDLE_EAST_AFRICA', 'LATIN_AMERICA', 'SOUTH_ASIA', name='paymentregion'), nullable=False),
        sa.Column('description', sa.Text(), nullable=True),
        sa.Column('logo_url', sa.String(500), nullable=True),
        sa.Column('documentation_url', sa.String(500), nullable=True),
        sa.Column('supported_currencies', postgresql.ARRAY(sa.String()), nullable=False),
        sa.Column('supported_countries', postgresql.ARRAY(sa.String()), nullable=False),
        sa.Column('supported_payment_methods', postgresql.ARRAY(sa.String()), server_default='{"card"}'),
        sa.Column('transaction_fee_percent', sa.Float(), nullable=False),
        sa.Column('fixed_fee_cents', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('international_fee_percent', sa.Float(), server_default='0'),
        sa.Column('currency_conversion_fee_percent', sa.Float(), server_default='0'),
        sa.Column('min_amount_cents', sa.Integer(), server_default='50'),
        sa.Column('max_amount_cents', sa.Integer(), server_default='99999999'),
        sa.Column('settlement_days', sa.Integer(), nullable=False, server_default='2'),
        sa.Column('settlement_currency', sa.String(3), nullable=True),
        sa.Column('supports_recurring', sa.Boolean(), server_default='false'),
        sa.Column('supports_refunds', sa.Boolean(), server_default='true'),
        sa.Column('supports_partial_refunds', sa.Boolean(), server_default='true'),
        sa.Column('supports_3ds', sa.Boolean(), server_default='false'),
        sa.Column('supports_webhooks', sa.Boolean(), server_default='true'),
        sa.Column('supports_instant_payouts', sa.Boolean(), server_default='false'),
        sa.Column('supports_saved_cards', sa.Boolean(), server_default='true'),
        sa.Column('api_version', sa.String(50), nullable=True),
        sa.Column('webhook_version', sa.String(50), nullable=True),
        sa.Column('test_mode_available', sa.Boolean(), server_default='true'),
        sa.Column('config', sa.JSON(), server_default='{}'),
        sa.Column('required_fields', postgresql.ARRAY(sa.String()), server_default='{}'),
        sa.Column('optional_fields', postgresql.ARRAY(sa.String()), server_default='{}'),
        sa.Column('is_active', sa.Boolean(), server_default='true'),
        sa.Column('is_test_mode', sa.Boolean(), server_default='true'),
        sa.Column('priority', sa.Integer(), server_default='100'),
        sa.Column('created_at', sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp()),
        sa.Column('updated_at', sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp()),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('gateway_id')
    )
    
    # Create indexes for payment_gateways
    op.create_index('idx_gateway_id', 'payment_gateways', ['gateway_id'])
    op.create_index('idx_gateway_region', 'payment_gateways', ['region'])
    op.create_index('idx_gateway_active', 'payment_gateways', ['is_active'])
    op.create_index('idx_gateway_region_active', 'payment_gateways', ['region', 'is_active'])
    op.create_index('idx_gateway_priority', 'payment_gateways', ['priority', 'is_active'])
    
    # Create gateway_transactions table
    op.create_table('gateway_transactions',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('gateway_id', sa.String(50), nullable=False),
        sa.Column('transaction_id', sa.String(255), nullable=False),
        sa.Column('booking_id', postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column('user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('amount', sa.Integer(), nullable=False),
        sa.Column('currency', sa.String(3), nullable=False),
        sa.Column('fee', sa.Integer(), server_default='0'),
        sa.Column('net_amount', sa.Integer(), nullable=True),
        sa.Column('status', sa.Enum('PENDING', 'PROCESSING', 'COMPLETED', 'FAILED', 'CANCELLED', 'REFUNDED', 'PARTIALLY_REFUNDED', name='paymentstatus'), nullable=False),
        sa.Column('payment_method_type', sa.String(50), nullable=True),
        sa.Column('payment_method_last4', sa.String(4), nullable=True),
        sa.Column('payment_method_brand', sa.String(50), nullable=True),
        sa.Column('customer_email', sa.String(255), nullable=True),
        sa.Column('customer_name', sa.String(255), nullable=True),
        sa.Column('customer_country', sa.String(2), nullable=True),
        sa.Column('gateway_response', sa.JSON(), server_default='{}'),
        sa.Column('gateway_error_code', sa.String(100), nullable=True),
        sa.Column('gateway_error_message', sa.Text(), nullable=True),
        sa.Column('webhook_data', sa.JSON(), server_default='{}'),
        sa.Column('webhook_received_at', sa.DateTime(), nullable=True),
        sa.Column('settlement_date', sa.DateTime(), nullable=True),
        sa.Column('settlement_amount', sa.Integer(), nullable=True),
        sa.Column('settlement_currency', sa.String(3), nullable=True),
        sa.Column('refunded_amount', sa.Integer(), server_default='0'),
        sa.Column('refund_count', sa.Integer(), server_default='0'),
        sa.Column('refund_data', sa.JSON(), server_default='{}'),
        sa.Column('three_ds_required', sa.Boolean(), server_default='false'),
        sa.Column('three_ds_succeeded', sa.Boolean(), nullable=True),
        sa.Column('metadata', sa.JSON(), server_default='{}'),
        sa.Column('description', sa.Text(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp()),
        sa.Column('updated_at', sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp()),
        sa.Column('completed_at', sa.DateTime(), nullable=True),
        sa.Column('failed_at', sa.DateTime(), nullable=True),
        sa.Column('refunded_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['booking_id'], ['bookings.id']),
        sa.ForeignKeyConstraint(['user_id'], ['users.id']),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('transaction_id')
    )
    
    # Create indexes for gateway_transactions
    op.create_index('idx_transaction_gateway_id', 'gateway_transactions', ['gateway_id'])
    op.create_index('idx_transaction_id', 'gateway_transactions', ['transaction_id'])
    op.create_index('idx_transaction_booking_id', 'gateway_transactions', ['booking_id'])
    op.create_index('idx_transaction_user_id', 'gateway_transactions', ['user_id'])
    op.create_index('idx_transaction_status', 'gateway_transactions', ['status'])
    op.create_index('idx_transaction_status_gateway', 'gateway_transactions', ['status', 'gateway_id'])
    op.create_index('idx_transaction_user_status', 'gateway_transactions', ['user_id', 'status'])
    op.create_index('idx_transaction_created_at', 'gateway_transactions', ['created_at'])
    
    # Create gateway_webhooks table
    op.create_table('gateway_webhooks',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('gateway_id', sa.String(50), nullable=False),
        sa.Column('event_type', sa.String(100), nullable=False),
        sa.Column('event_id', sa.String(255), nullable=True),
        sa.Column('payload', sa.JSON(), nullable=False),
        sa.Column('signature', sa.Text(), nullable=True),
        sa.Column('headers', sa.JSON(), nullable=True),
        sa.Column('processed', sa.Boolean(), server_default='false'),
        sa.Column('processed_at', sa.DateTime(), nullable=True),
        sa.Column('processing_result', sa.JSON(), nullable=True),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('retry_count', sa.Integer(), server_default='0'),
        sa.Column('created_at', sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp()),
        sa.PrimaryKeyConstraint('id')
    )
    
    # Create indexes for gateway_webhooks
    op.create_index('idx_webhook_gateway_id', 'gateway_webhooks', ['gateway_id'])
    op.create_index('idx_webhook_event_type', 'gateway_webhooks', ['event_type'])
    op.create_index('idx_webhook_processed', 'gateway_webhooks', ['processed'])
    op.create_index('idx_webhook_created_at', 'gateway_webhooks', ['created_at'])
    
    # Create user_payment_preferences table
    op.create_table('user_payment_preferences',
        sa.Column('id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('user_id', postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column('preferred_gateways', sa.JSON(), server_default='{}'),
        sa.Column('saved_payment_methods', sa.JSON(), server_default='[]'),
        sa.Column('billing_address', sa.JSON(), server_default='{}'),
        sa.Column('tax_id', sa.String(100), nullable=True),
        sa.Column('preferred_currency', sa.String(3), nullable=True),
        sa.Column('auto_select_gateway', sa.Boolean(), server_default='true'),
        sa.Column('save_payment_methods', sa.Boolean(), server_default='true'),
        sa.Column('total_transactions', sa.Integer(), server_default='0'),
        sa.Column('total_amount_spent', sa.Integer(), server_default='0'),
        sa.Column('last_transaction_date', sa.DateTime(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp()),
        sa.Column('updated_at', sa.DateTime(), nullable=False, server_default=sa.func.current_timestamp()),
        sa.ForeignKeyConstraint(['user_id'], ['users.id']),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('user_id')
    )
    
    # Create index for user_payment_preferences
    op.create_index('idx_payment_pref_user_id', 'user_payment_preferences', ['user_id'])


def downgrade():
    # Drop tables in reverse order
    op.drop_index('idx_payment_pref_user_id', table_name='user_payment_preferences')
    op.drop_table('user_payment_preferences')
    
    op.drop_index('idx_webhook_created_at', table_name='gateway_webhooks')
    op.drop_index('idx_webhook_processed', table_name='gateway_webhooks')
    op.drop_index('idx_webhook_event_type', table_name='gateway_webhooks')
    op.drop_index('idx_webhook_gateway_id', table_name='gateway_webhooks')
    op.drop_table('gateway_webhooks')
    
    op.drop_index('idx_transaction_created_at', table_name='gateway_transactions')
    op.drop_index('idx_transaction_user_status', table_name='gateway_transactions')
    op.drop_index('idx_transaction_status_gateway', table_name='gateway_transactions')
    op.drop_index('idx_transaction_status', table_name='gateway_transactions')
    op.drop_index('idx_transaction_user_id', table_name='gateway_transactions')
    op.drop_index('idx_transaction_booking_id', table_name='gateway_transactions')
    op.drop_index('idx_transaction_id', table_name='gateway_transactions')
    op.drop_index('idx_transaction_gateway_id', table_name='gateway_transactions')
    op.drop_table('gateway_transactions')
    
    op.drop_index('idx_gateway_priority', table_name='payment_gateways')
    op.drop_index('idx_gateway_region_active', table_name='payment_gateways')
    op.drop_index('idx_gateway_active', table_name='payment_gateways')
    op.drop_index('idx_gateway_region', table_name='payment_gateways')
    op.drop_index('idx_gateway_id', table_name='payment_gateways')
    op.drop_table('payment_gateways')
    
    # Drop enums
    op.execute('DROP TYPE IF EXISTS paymentstatus')
    op.execute('DROP TYPE IF EXISTS paymentregion')
