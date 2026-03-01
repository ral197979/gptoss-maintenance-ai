"""Complete v6.1.0 migrations - All enterprise features

Revision ID: v6_1_0_complete
Create Date: 2026-01-26
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

def upgrade():
    # Tenants table
    op.create_table('tenants',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('name', sa.String(200), nullable=False),
        sa.Column('slug', sa.String(100), unique=True, nullable=False),
        sa.Column('subdomain', sa.String(100), unique=True),
        sa.Column('custom_domain', sa.String(200), unique=True),
        sa.Column('logo_url', sa.String(500)),
        sa.Column('primary_color', sa.String(7), default='#667eea'),
        sa.Column('secondary_color', sa.String(7), default='#764ba2'),
        sa.Column('contact_email', sa.String(200)),
        sa.Column('plan', sa.String(50), default='trial'),
        sa.Column('max_users', sa.Integer(), default=10),
        sa.Column('max_coaches', sa.Integer(), default=5),
        sa.Column('is_active', sa.Boolean(), default=True),
        sa.Column('features', JSONB, default={}),
        sa.Column('created_at', sa.DateTime(), default=sa.func.now())
    )
    
    # Device tokens for push notifications
    op.create_table('device_tokens',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('user_id', sa.Integer(), sa.ForeignKey('users.id')),
        sa.Column('tenant_id', sa.Integer(), sa.ForeignKey('tenants.id')),
        sa.Column('token', sa.String(500), unique=True, nullable=False),
        sa.Column('platform', sa.String(20), nullable=False),
        sa.Column('device_info', JSONB, default={}),
        sa.Column('is_active', sa.Boolean(), default=True),
        sa.Column('created_at', sa.DateTime(), default=sa.func.now())
    )
    
    # Notification campaigns
    op.create_table('notification_campaigns',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('tenant_id', sa.Integer(), sa.ForeignKey('tenants.id')),
        sa.Column('created_by', sa.Integer(), sa.ForeignKey('users.id')),
        sa.Column('name', sa.String(200), nullable=False),
        sa.Column('title', sa.String(200), nullable=False),
        sa.Column('body', sa.Text(), nullable=False),
        sa.Column('status', sa.String(20), default='draft'),
        sa.Column('recipients_count', sa.Integer(), default=0),
        sa.Column('created_at', sa.DateTime(), default=sa.func.now())
    )
    
    # API keys for API monetization
    op.create_table('api_keys',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('user_id', sa.Integer(), sa.ForeignKey('users.id')),
        sa.Column('tenant_id', sa.Integer(), sa.ForeignKey('tenants.id')),
        sa.Column('key', sa.String(64), unique=True, nullable=False),
        sa.Column('name', sa.String(200), nullable=False),
        sa.Column('tier', sa.String(50), default='free'),
        sa.Column('rate_limit', sa.Integer(), default=60),
        sa.Column('monthly_quota', sa.Integer(), default=1000),
        sa.Column('current_usage', sa.Integer(), default=0),
        sa.Column('is_active', sa.Boolean(), default=True),
        sa.Column('created_at', sa.DateTime(), default=sa.func.now())
    )
    
    # API usage tracking
    op.create_table('api_usage',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('api_key_id', sa.Integer(), sa.ForeignKey('api_keys.id')),
        sa.Column('endpoint', sa.String(200), nullable=False),
        sa.Column('method', sa.String(10)),
        sa.Column('status_code', sa.Integer()),
        sa.Column('response_time', sa.Float()),
        sa.Column('timestamp', sa.DateTime(), default=sa.func.now())
    )
    
    # Add tenant_id to existing tables
    op.add_column('users', sa.Column('tenant_id', sa.Integer(), sa.ForeignKey('tenants.id')))
    op.add_column('listings', sa.Column('tenant_id', sa.Integer(), sa.ForeignKey('tenants.id')))
    
    # Create indexes
    op.create_index('idx_tenant_slug', 'tenants', ['slug'])
    op.create_index('idx_device_token', 'device_tokens', ['token'])
    op.create_index('idx_api_key', 'api_keys', ['key'])
    
    # Create default tenant
    op.execute("""
        INSERT INTO tenants (name, slug, is_active, plan, max_users, max_coaches)
        VALUES ('CoachConnect', 'default', true, 'enterprise', 1000, 1000)
    """)

def downgrade():
    op.drop_index('idx_api_key', 'api_keys')
    op.drop_index('idx_device_token', 'device_tokens')
    op.drop_index('idx_tenant_slug', 'tenants')
    
    op.drop_column('listings', 'tenant_id')
    op.drop_column('users', 'tenant_id')
    
    op.drop_table('api_usage')
    op.drop_table('api_keys')
    op.drop_table('notification_campaigns')
    op.drop_table('device_tokens')
    op.drop_table('tenants')
