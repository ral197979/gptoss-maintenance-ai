"""Add Philippines payment gateways (PayMaya, GCash, GrabPay)

Revision ID: 45000001
Revises: 44000001
Create Date: 2025-10-09 18:00:00.000000

This migration adds three new payment gateways for the Philippines market:
- PayMaya (Maya): Leading digital payment platform
- GCash: #1 mobile wallet in the Philippines
- GrabPay: Southeast Asia super app digital wallet

No schema changes - only seed data addition via seed_payment_gateways.py
"""
from alembic import op
import sqlalchemy as sa
from datetime import datetime

# revision identifiers, used by Alembic.
revision = '45000001'
down_revision = '44000001'
branch_labels = None
depends_on = None


def upgrade():
    """
    Migration note: This version adds 3 new payment gateways.
    Run seed script after migration:
    python backend/seed_payment_gateways.py
    
    The seed script is idempotent and will only add new gateways,
    not overwrite existing ones.
    """
    pass


def downgrade():
    """
    To rollback, manually remove the three gateways:
    DELETE FROM payment_gateways WHERE gateway_id IN ('paymaya_ph', 'gcash_ph', 'grabpay_sea');
    """
    pass
