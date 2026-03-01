"""Add multi-tenant support

Revision ID: v6_1_0_tenants
Create Date: 2026-01-26
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

def upgrade():
    # Create tenants table
    op.create_table('tenants',
        sa.Column('id', sa.Integer(), primary_key=True),
        sa.Column('name', sa.String(200), nullable=False),
        sa.Column('slug', sa.String(100), unique=True, nullable=False),
        sa.Column('subdomain', sa.String(100), unique=True),
        sa.Column('custom_domain', sa.String(200), unique=True),
        sa.Column('logo_url', sa.String(500)),
        sa.Column('favicon_url', sa.String(500)),
        sa.Column('primary_color', sa.String(7), default='#667eea'),
        sa.Column('secondary_color', sa.String(7), default='#764ba2'),
        sa.Column('contact_email', sa.String(200)),
        sa.Column('contact_phone', sa.String(50)),
        sa.Column('support_email', sa.String(200)),
        sa.Column('plan', sa.String(50), default='trial'),
        sa.Column('max_users', sa.Integer(), default=10),
        sa.Column('max_coaches', sa.Integer(), default=5),
        sa.Column('stripe_customer_id', sa.String(100)),
        sa.Column('stripe_subscription_id', sa.String(100)),
        sa.Column('is_active', sa.Boolean(), default=True, nullable=False),
        sa.Column('trial_ends_at', sa.DateTime()),
        sa.Column('suspended_at', sa.DateTime()),
        sa.Column('settings', JSONB, default={}),
        sa.Column('features', JSONB, default={}),
        sa.Column('created_at', sa.DateTime(), default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(), default=sa.func.now(), onupdate=sa.func.now())
    )
    
    # Add indexes
    op.create_index('idx_tenant_slug', 'tenants', ['slug'])
    op.create_index('idx_tenant_subdomain', 'tenants', ['subdomain'])
    op.create_index('idx_tenant_custom_domain', 'tenants', ['custom_domain'])
    
    # Add tenant_id to existing tables
    op.add_column('users', sa.Column('tenant_id', sa.Integer(), sa.ForeignKey('tenants.id')))
    op.add_column('listings', sa.Column('tenant_id', sa.Integer(), sa.ForeignKey('tenants.id')))
    
    # Create default tenant
    op.execute("""
        INSERT INTO tenants (name, slug, subdomain, is_active, plan)
        VALUES ('CoachConnect', 'default', NULL, true, 'enterprise')
    """)

def downgrade():
    op.drop_column('listings', 'tenant_id')
    op.drop_column('users', 'tenant_id')
    op.drop_index('idx_tenant_custom_domain', 'tenants')
    op.drop_index('idx_tenant_subdomain', 'tenants')
    op.drop_index('idx_tenant_slug', 'tenants')
    op.drop_table('tenants')
