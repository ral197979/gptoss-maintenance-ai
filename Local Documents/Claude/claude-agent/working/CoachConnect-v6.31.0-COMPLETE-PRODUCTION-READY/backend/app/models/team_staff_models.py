"""Team Staff & Permissions - v6.28.0"""
from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class StaffMember(db.Model):
    """Staff member profiles"""
    __tablename__ = 'staff_members'
    __table_args__ = {'extend_existing': True}
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, unique=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    employee_id = db.Column(db.String(50), unique=True)
    role = db.Column(db.String(100), nullable=False)
    title = db.Column(db.String(255))
    department = db.Column(db.String(100))
    reports_to_id = db.Column(db.Integer, db.ForeignKey('staff_members.id'))
    employment_type = db.Column(db.String(50), default='full_time')
    employment_status = db.Column(db.String(50), default='active')
    hire_date = db.Column(db.Date, nullable=False)
    termination_date = db.Column(db.Date)
    compensation_type = db.Column(db.String(50))
    base_salary = db.Column(db.Float)
    hourly_rate = db.Column(db.Float)
    commission_enabled = db.Column(db.Boolean, default=False)
    default_commission_rate = db.Column(db.Float)
    commission_structure = db.Column(db.JSON, default={})
    permission_level = db.Column(db.String(50), default='standard')
    custom_permissions = db.Column(db.JSON, default={})
    default_schedule = db.Column(db.JSON, default={})
    max_weekly_hours = db.Column(db.Integer)
    specialties = db.Column(db.JSON, default=[])
    certifications = db.Column(db.JSON, default=[])
    languages = db.Column(db.JSON, default=[])
    max_active_clients = db.Column(db.Integer)
    current_client_count = db.Column(db.Integer, default=0)
    accepts_new_clients = db.Column(db.Boolean, default=True)
    performance_rating = db.Column(db.Float)
    total_revenue_generated = db.Column(db.Float, default=0)
    total_sessions_conducted = db.Column(db.Integer, default=0)
    client_satisfaction_avg = db.Column(db.Float)
    work_email = db.Column(db.String(255))
    work_phone = db.Column(db.String(50))
    emergency_contact = db.Column(db.JSON, default={})
    bio = db.Column(db.Text)
    internal_notes = db.Column(db.Text)
    is_active = db.Column(db.Boolean, default=True)
    is_visible_to_clients = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    user = db.relationship('User', foreign_keys=[user_id], backref='staff_profile')
    organization = db.relationship('User', foreign_keys=[organization_id], backref='staff_members')
    reports_to = db.relationship('StaffMember', remote_side=[id], backref='direct_reports')

class Role(db.Model):
    """Role definitions"""
    __tablename__ = 'roles'
    __table_args__ = {'extend_existing': True}
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    name = db.Column(db.String(100), nullable=False)
    description = db.Column(db.Text)
    hierarchy_level = db.Column(db.Integer)
    permissions = db.Column(db.JSON, default={}, nullable=False)
    is_default = db.Column(db.Boolean, default=False)
    is_custom = db.Column(db.Boolean, default=False)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    organization = db.relationship('User', backref='roles')

class ClientAssignment(db.Model):
    """Client assignments"""
    __tablename__ = 'client_assignments'
    __table_args__ = {'extend_existing': True}
    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    staff_id = db.Column(db.Integer, db.ForeignKey('staff_members.id'), nullable=False, index=True)
    assignment_type = db.Column(db.String(50), default='primary')
    staff_role = db.Column(db.String(100))
    status = db.Column(db.String(50), default='active')
    assigned_at = db.Column(db.DateTime, default=datetime.utcnow)
    start_date = db.Column(db.Date)
    end_date = db.Column(db.Date)
    assignment_reason = db.Column(db.Text)
    specialty_match = db.Column(db.String(255))
    transferred_from_id = db.Column(db.Integer, db.ForeignKey('staff_members.id'))
    transfer_reason = db.Column(db.Text)
    transfer_date = db.Column(db.DateTime)
    sessions_completed = db.Column(db.Integer, default=0)
    revenue_generated = db.Column(db.Float, default=0)
    client_satisfaction = db.Column(db.Float)
    notes = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    client = db.relationship('User', backref='staff_assignments')
    staff = db.relationship('StaffMember', foreign_keys=[staff_id], backref='client_assignments')
    transferred_from = db.relationship('StaffMember', foreign_keys=[transferred_from_id], backref='transferred_clients')

class Team(db.Model):
    """Teams"""
    __tablename__ = 'teams'
    __table_args__ = {'extend_existing': True}
    id = db.Column(db.Integer, primary_key=True)
    organization_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    team_leader_id = db.Column(db.Integer, db.ForeignKey('staff_members.id'))
    team_type = db.Column(db.String(100))
    member_ids = db.Column(db.JSON, default=[])
    member_count = db.Column(db.Integer, default=0)
    total_clients = db.Column(db.Integer, default=0)
    total_revenue = db.Column(db.Float, default=0)
    average_satisfaction = db.Column(db.Float)
    revenue_goal = db.Column(db.Float)
    client_goal = db.Column(db.Integer)
    location = db.Column(db.String(255))
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    organization = db.relationship('User', backref='teams')
    team_leader = db.relationship('StaffMember', backref='led_teams')

class StaffSchedule(db.Model):
    """Staff scheduling"""
    __tablename__ = 'staff_schedules'
    __table_args__ = {'extend_existing': True}
    id = db.Column(db.Integer, primary_key=True)
    staff_id = db.Column(db.Integer, db.ForeignKey('staff_members.id'), nullable=False, index=True)
    schedule_type = db.Column(db.String(50), default='recurring')
    day_of_week = db.Column(db.Integer)
    start_time = db.Column(db.Time)
    end_time = db.Column(db.Time)
    specific_date = db.Column(db.Date)
    is_time_off = db.Column(db.Boolean, default=False)
    time_off_type = db.Column(db.String(50))
    time_off_reason = db.Column(db.String(500))
    is_available = db.Column(db.Boolean, default=True)
    location = db.Column(db.String(255))
    effective_from = db.Column(db.Date)
    effective_until = db.Column(db.Date)
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    staff = db.relationship('StaffMember', backref='schedules')
