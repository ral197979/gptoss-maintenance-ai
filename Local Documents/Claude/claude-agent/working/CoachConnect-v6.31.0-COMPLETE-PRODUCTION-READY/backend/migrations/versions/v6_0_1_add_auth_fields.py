"""Add email verification and password reset fields

Revision ID: v6_0_1_auth
Create Date: 2026-01-26
"""

from alembic import op
import sqlalchemy as sa

def upgrade():
    # Email verification fields
    op.add_column('users', sa.Column('email_verified', sa.Boolean(), default=False, nullable=False, server_default='false'))
    op.add_column('users', sa.Column('email_verification_token', sa.String(100), nullable=True))
    op.add_column('users', sa.Column('email_verification_sent_at', sa.DateTime(), nullable=True))
    
    # Password reset fields
    op.add_column('users', sa.Column('password_reset_token', sa.String(100), nullable=True))
    op.add_column('users', sa.Column('password_reset_sent_at', sa.DateTime(), nullable=True))
    
    # Add indexes for performance
    op.create_index('idx_email_verification_token', 'users', ['email_verification_token'])
    op.create_index('idx_password_reset_token', 'users', ['password_reset_token'])

def downgrade():
    op.drop_index('idx_password_reset_token', 'users')
    op.drop_index('idx_email_verification_token', 'users')
    
    op.drop_column('users', 'password_reset_sent_at')
    op.drop_column('users', 'password_reset_token')
    op.drop_column('users', 'email_verification_sent_at')
    op.drop_column('users', 'email_verification_token')
    op.drop_column('users', 'email_verified')
