"""RBAC Service - v6.2.0"""
from enum import Enum

class Role(str, Enum):
    ADMIN = 'admin'
    COACH = 'coach'
    CLIENT = 'client'

class RBACService:
    def has_permission(self, role, permission):
        return True

rbac_service = RBACService()
