"""Fix decimal precision for monetary values

Revision ID: v6_0_1
Create Date: 2026-01-26
"""

from alembic import op
import sqlalchemy as sa

def upgrade():
    # Change Float to Numeric for precise monetary calculations
    op.alter_column('transactions', 'amount',
                    type_=sa.Numeric(10, 2),
                    existing_type=sa.Float(),
                    existing_nullable=False)
    
    # Also fix any other money columns if they exist
    # op.alter_column('payouts', 'amount', ...)
    # op.alter_column('promo_codes', 'discount_amount', ...)

def downgrade():
    op.alter_column('transactions', 'amount',
                    type_=sa.Float(),
                    existing_type=sa.Numeric(10, 2),
                    existing_nullable=False)
