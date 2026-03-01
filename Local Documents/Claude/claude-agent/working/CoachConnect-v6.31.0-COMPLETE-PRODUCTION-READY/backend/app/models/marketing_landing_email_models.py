"""
Landing Pages, Lead Magnets & Email Campaigns - v6.24.0
Marketing automation for client acquisition
"""

from app import db
from datetime import datetime
from sqlalchemy.dialects.postgresql import JSON

class LandingPage(db.Model):
    """Marketing landing pages for lead generation"""
    __tablename__ = 'landing_pages'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Page Info
    name = db.Column(db.String(255), nullable=False)
    title = db.Column(db.String(500), nullable=False)
    
    # URL
    slug = db.Column(db.String(500), unique=True, index=True)
    custom_domain = db.Column(db.String(500))  # Optional custom domain
    
    # Page Type
    page_type = db.Column(db.String(50), default='lead_capture')
    # lead_capture, webinar_registration, consultation_booking, 
    # course_sales, download, thank_you, coming_soon
    
    # Template
    template_id = db.Column(db.Integer)
    template_name = db.Column(db.String(100))
    
    # Content Structure (JSON)
    sections = db.Column(db.JSON, default=[])
    # [
    #   {"type": "hero", "headline": "...", "subheadline": "...", "image": "...", "cta": "..."},
    #   {"type": "benefits", "items": [...]},
    #   {"type": "testimonials", "items": [...]},
    #   {"type": "cta", "text": "...", "button": "..."}
    # ]
    
    # Hero Section
    hero_headline = db.Column(db.String(500))
    hero_subheadline = db.Column(db.Text)
    hero_image_url = db.Column(db.String(500))
    hero_video_url = db.Column(db.String(500))
    
    # Call-to-Action
    cta_text = db.Column(db.String(255), default='Get Started')
    cta_button_color = db.Column(db.String(7))  # Hex color
    cta_button_text_color = db.Column(db.String(7))
    
    # Form Fields
    form_fields = db.Column(db.JSON, default=[])
    # [{"field": "name", "required": true}, {"field": "email", "required": true}]
    
    # Lead Magnet
    lead_magnet_id = db.Column(db.Integer, db.ForeignKey('lead_magnets.id'))
    
    # Sales Funnel
    funnel_id = db.Column(db.Integer, db.ForeignKey('sales_funnels.id'))
    
    # Email Campaign (trigger on submission)
    email_campaign_id = db.Column(db.Integer, db.ForeignKey('email_campaigns.id'))
    
    # Design
    primary_color = db.Column(db.String(7))
    secondary_color = db.Column(db.String(7))
    font_family = db.Column(db.String(100))
    
    # SEO
    meta_title = db.Column(db.String(255))
    meta_description = db.Column(db.Text)
    meta_keywords = db.Column(db.String(500))
    og_image_url = db.Column(db.String(500))
    
    # Tracking
    facebook_pixel_id = db.Column(db.String(100))
    google_analytics_id = db.Column(db.String(100))
    google_tag_manager_id = db.Column(db.String(100))
    
    # A/B Testing
    is_variant = db.Column(db.Boolean, default=False)
    parent_page_id = db.Column(db.Integer, db.ForeignKey('landing_pages.id'))
    variant_name = db.Column(db.String(100))  # A, B, C
    
    # Stats
    total_views = db.Column(db.Integer, default=0)
    unique_visitors = db.Column(db.Integer, default=0)
    total_submissions = db.Column(db.Integer, default=0)
    conversion_rate = db.Column(db.Float)  # Percentage
    
    # Status
    status = db.Column(db.String(50), default='draft')
    # draft, published, archived
    
    is_published = db.Column(db.Boolean, default=False)
    published_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='landing_pages')
    lead_magnet = db.relationship('LeadMagnet', backref='landing_pages')
    funnel = db.relationship('SalesFunnel', backref='landing_pages')
    email_campaign = db.relationship('EmailCampaign', backref='landing_pages')
    parent_page = db.relationship('LandingPage', remote_side=[id], backref='variants')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'title': self.title,
            'url': {
                'slug': self.slug,
                'custom_domain': self.custom_domain
            },
            'type': self.page_type,
            'template': {
                'id': self.template_id,
                'name': self.template_name
            },
            'sections': self.sections,
            'hero': {
                'headline': self.hero_headline,
                'subheadline': self.hero_subheadline,
                'image': self.hero_image_url,
                'video': self.hero_video_url
            },
            'cta': {
                'text': self.cta_text,
                'button_color': self.cta_button_color,
                'text_color': self.cta_button_text_color
            },
            'form_fields': self.form_fields,
            'connections': {
                'lead_magnet_id': self.lead_magnet_id,
                'funnel_id': self.funnel_id,
                'email_campaign_id': self.email_campaign_id
            },
            'design': {
                'primary_color': self.primary_color,
                'secondary_color': self.secondary_color,
                'font': self.font_family
            },
            'seo': {
                'title': self.meta_title,
                'description': self.meta_description,
                'keywords': self.meta_keywords,
                'og_image': self.og_image_url
            },
            'tracking': {
                'facebook_pixel': self.facebook_pixel_id,
                'google_analytics': self.google_analytics_id,
                'google_tag_manager': self.google_tag_manager_id
            },
            'ab_testing': {
                'is_variant': self.is_variant,
                'parent_id': self.parent_page_id,
                'variant': self.variant_name
            },
            'stats': {
                'views': self.total_views,
                'unique_visitors': self.unique_visitors,
                'submissions': self.total_submissions,
                'conversion_rate': self.conversion_rate
            },
            'status': self.status,
            'is_published': self.is_published,
            'published_at': self.published_at.isoformat() if self.published_at else None
        }


class LeadMagnet(db.Model):
    """Free offers to capture leads"""
    __tablename__ = 'lead_magnets'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Lead Magnet Info
    name = db.Column(db.String(255), nullable=False)
    title = db.Column(db.String(500), nullable=False)
    description = db.Column(db.Text)
    
    # Type
    magnet_type = db.Column(db.String(50), nullable=False)
    # ebook, guide, checklist, template, video, webinar, 
    # assessment, quiz, free_trial, consultation
    
    # Delivery
    delivery_method = db.Column(db.String(50), default='download')
    # download, email, access_portal, video_link
    
    # File
    file_url = db.Column(db.String(500))
    file_size_bytes = db.Column(db.BigInteger)
    file_type = db.Column(db.String(100))
    
    # Thumbnail
    thumbnail_url = db.Column(db.String(500))
    
    # Access
    requires_email = db.Column(db.Boolean, default=True)
    requires_phone = db.Column(db.Boolean, default=False)
    
    # Thank You Page
    thank_you_page_id = db.Column(db.Integer, db.ForeignKey('landing_pages.id'))
    thank_you_message = db.Column(db.Text)
    
    # Email Follow-up
    send_followup_email = db.Column(db.Boolean, default=True)
    followup_email_campaign_id = db.Column(db.Integer, db.ForeignKey('email_campaigns.id'))
    
    # Stats
    total_downloads = db.Column(db.Integer, default=0)
    conversion_to_client_count = db.Column(db.Integer, default=0)
    conversion_to_client_rate = db.Column(db.Float)  # Percentage
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', backref='lead_magnets')
    thank_you_page = db.relationship('LandingPage', foreign_keys=[thank_you_page_id], backref='lead_magnet_thank_yous')
    followup_campaign = db.relationship('EmailCampaign', backref='lead_magnet_followups')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'title': self.title,
            'description': self.description,
            'type': self.magnet_type,
            'delivery': {
                'method': self.delivery_method,
                'file_url': self.file_url,
                'file_size': self.file_size_bytes,
                'file_type': self.file_type
            },
            'thumbnail_url': self.thumbnail_url,
            'requirements': {
                'email': self.requires_email,
                'phone': self.requires_phone
            },
            'thank_you': {
                'page_id': self.thank_you_page_id,
                'message': self.thank_you_message
            },
            'followup': {
                'send_email': self.send_followup_email,
                'campaign_id': self.followup_email_campaign_id
            },
            'stats': {
                'downloads': self.total_downloads,
                'conversions': self.conversion_to_client_count,
                'conversion_rate': self.conversion_to_client_rate
            },
            'is_active': self.is_active
        }


class Lead(db.Model):
    """Captured leads from marketing activities"""
    __tablename__ = 'leads'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False, index=True)
    
    # Contact Info
    first_name = db.Column(db.String(255))
    last_name = db.Column(db.String(255))
    email = db.Column(db.String(255), nullable=False, index=True)
    phone = db.Column(db.String(50))
    
    # Source
    source = db.Column(db.String(100))
    # landing_page, lead_magnet, webinar, referral, social_media, organic
    
    landing_page_id = db.Column(db.Integer, db.ForeignKey('landing_pages.id'))
    lead_magnet_id = db.Column(db.Integer, db.ForeignKey('lead_magnets.id'))
    
    # UTM Parameters
    utm_source = db.Column(db.String(255))
    utm_medium = db.Column(db.String(255))
    utm_campaign = db.Column(db.String(255))
    utm_term = db.Column(db.String(255))
    utm_content = db.Column(db.String(255))
    
    # Lead Score
    lead_score = db.Column(db.Integer, default=0)
    # 0-100, calculated based on engagement
    
    # Status
    status = db.Column(db.String(50), default='new')
    # new, contacted, qualified, converted, lost, unsubscribed
    
    # Qualification
    is_qualified = db.Column(db.Boolean, default=False)
    qualified_at = db.Column(db.DateTime)
    
    # Conversion
    converted_to_client = db.Column(db.Boolean, default=False)
    converted_at = db.Column(db.DateTime)
    client_id = db.Column(db.Integer, db.ForeignKey('users.id'))
    
    # Custom Fields
    custom_data = db.Column(db.JSON, default={})
    # {"company": "Acme", "role": "Manager", "goals": "..."}
    
    # Tags
    tags = db.Column(db.JSON, default=[])
    
    # Notes
    notes = db.Column(db.Text)
    
    # Email Engagement
    emails_sent = db.Column(db.Integer, default=0)
    emails_opened = db.Column(db.Integer, default=0)
    emails_clicked = db.Column(db.Integer, default=0)
    last_email_opened_at = db.Column(db.DateTime)
    
    # Subscribed
    is_subscribed = db.Column(db.Boolean, default=True)
    unsubscribed_at = db.Column(db.DateTime)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow, index=True)
    last_activity_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    # Relationships
    coach = db.relationship('User', foreign_keys=[coach_id], backref='leads')
    landing_page = db.relationship('LandingPage', backref='leads')
    lead_magnet = db.relationship('LeadMagnet', backref='leads')
    client = db.relationship('User', foreign_keys=[client_id], backref='converted_from_lead')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'contact': {
                'first_name': self.first_name,
                'last_name': self.last_name,
                'email': self.email,
                'phone': self.phone
            },
            'source': {
                'type': self.source,
                'landing_page_id': self.landing_page_id,
                'lead_magnet_id': self.lead_magnet_id
            },
            'utm': {
                'source': self.utm_source,
                'medium': self.utm_medium,
                'campaign': self.utm_campaign,
                'term': self.utm_term,
                'content': self.utm_content
            },
            'lead_score': self.lead_score,
            'status': self.status,
            'qualification': {
                'is_qualified': self.is_qualified,
                'qualified_at': self.qualified_at.isoformat() if self.qualified_at else None
            },
            'conversion': {
                'converted': self.converted_to_client,
                'converted_at': self.converted_at.isoformat() if self.converted_at else None,
                'client_id': self.client_id
            },
            'custom_data': self.custom_data,
            'tags': self.tags,
            'notes': self.notes,
            'email_engagement': {
                'sent': self.emails_sent,
                'opened': self.emails_opened,
                'clicked': self.emails_clicked,
                'last_opened': self.last_email_opened_at.isoformat() if self.last_email_opened_at else None
            },
            'subscribed': self.is_subscribed,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'last_activity': self.last_activity_at.isoformat() if self.last_activity_at else None
        }


class EmailCampaign(db.Model):
    """Automated email sequences"""
    __tablename__ = 'email_campaigns'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    coach_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    
    # Campaign Info
    name = db.Column(db.String(255), nullable=False)
    description = db.Column(db.Text)
    
    # Type
    campaign_type = db.Column(db.String(50), default='drip')
    # drip, broadcast, welcome, nurture, re_engagement, promotional
    
    # Trigger
    trigger_type = db.Column(db.String(50))
    # lead_capture, lead_magnet_download, webinar_registration, 
    # manual, specific_date, tag_added
    
    trigger_config = db.Column(db.JSON, default={})
    
    # Goal
    campaign_goal = db.Column(db.String(100))
    # consultation_booking, course_purchase, client_conversion, engagement
    
    # Settings
    send_from_name = db.Column(db.String(255))
    send_from_email = db.Column(db.String(255))
    reply_to_email = db.Column(db.String(255))
    
    # Status
    status = db.Column(db.String(50), default='draft')
    # draft, active, paused, completed
    
    is_active = db.Column(db.Boolean, default=False)
    
    # Stats
    total_subscribers = db.Column(db.Integer, default=0)
    total_emails_sent = db.Column(db.Integer, default=0)
    total_opens = db.Column(db.Integer, default=0)
    total_clicks = db.Column(db.Integer, default=0)
    total_conversions = db.Column(db.Integer, default=0)
    
    average_open_rate = db.Column(db.Float)
    average_click_rate = db.Column(db.Float)
    conversion_rate = db.Column(db.Float)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    started_at = db.Column(db.DateTime)
    
    # Relationships
    coach = db.relationship('User', backref='email_campaigns')
    
    def to_dict(self):
        return {
            'id': self.id,
            'coach_id': self.coach_id,
            'name': self.name,
            'description': self.description,
            'type': self.campaign_type,
            'trigger': {
                'type': self.trigger_type,
                'config': self.trigger_config
            },
            'goal': self.campaign_goal,
            'settings': {
                'from_name': self.send_from_name,
                'from_email': self.send_from_email,
                'reply_to': self.reply_to_email
            },
            'status': self.status,
            'is_active': self.is_active,
            'stats': {
                'subscribers': self.total_subscribers,
                'emails_sent': self.total_emails_sent,
                'opens': self.total_opens,
                'clicks': self.total_clicks,
                'conversions': self.total_conversions,
                'open_rate': self.average_open_rate,
                'click_rate': self.average_click_rate,
                'conversion_rate': self.conversion_rate
            },
            'started_at': self.started_at.isoformat() if self.started_at else None
        }


class CampaignEmail(db.Model):
    """Individual emails within campaigns"""
    __tablename__ = 'campaign_emails'
    __table_args__ = {'extend_existing': True}
    
    id = db.Column(db.Integer, primary_key=True)
    campaign_id = db.Column(db.Integer, db.ForeignKey('email_campaigns.id'), nullable=False)
    
    # Email Info
    name = db.Column(db.String(255), nullable=False)
    subject_line = db.Column(db.String(500), nullable=False)
    preview_text = db.Column(db.String(255))
    
    # Content
    body_html = db.Column(db.Text)
    body_plain_text = db.Column(db.Text)
    
    # Order in Sequence
    sequence_order = db.Column(db.Integer, nullable=False)
    
    # Timing
    send_delay_days = db.Column(db.Integer, default=0)
    send_delay_hours = db.Column(db.Integer, default=0)
    send_delay_minutes = db.Column(db.Integer, default=0)
    
    send_time_of_day = db.Column(db.String(10))  # "09:00" (optional)
    
    # Personalization
    use_personalization = db.Column(db.Boolean, default=True)
    # {{first_name}}, {{coach_name}}, etc.
    
    # Attachments
    has_attachments = db.Column(db.Boolean, default=False)
    attachments = db.Column(db.JSON, default=[])
    
    # Call-to-Action
    cta_text = db.Column(db.String(255))
    cta_url = db.Column(db.String(500))
    
    # A/B Testing
    is_ab_test = db.Column(db.Boolean, default=False)
    ab_test_percentage = db.Column(db.Integer)  # Send to X% for testing
    
    # Stats
    total_sent = db.Column(db.Integer, default=0)
    total_delivered = db.Column(db.Integer, default=0)
    total_opened = db.Column(db.Integer, default=0)
    total_clicked = db.Column(db.Integer, default=0)
    total_bounced = db.Column(db.Integer, default=0)
    total_unsubscribed = db.Column(db.Integer, default=0)
    
    open_rate = db.Column(db.Float)
    click_rate = db.Column(db.Float)
    
    # Status
    is_active = db.Column(db.Boolean, default=True)
    
    # Timestamps
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    campaign = db.relationship('EmailCampaign', backref='emails')
    
    def to_dict(self):
        return {
            'id': self.id,
            'campaign_id': self.campaign_id,
            'name': self.name,
            'subject': self.subject_line,
            'preview': self.preview_text,
            'content': {
                'html': self.body_html,
                'plain_text': self.body_plain_text
            },
            'sequence': self.sequence_order,
            'timing': {
                'delay_days': self.send_delay_days,
                'delay_hours': self.send_delay_hours,
                'delay_minutes': self.send_delay_minutes,
                'time_of_day': self.send_time_of_day
            },
            'personalization': self.use_personalization,
            'attachments': {
                'has': self.has_attachments,
                'files': self.attachments
            },
            'cta': {
                'text': self.cta_text,
                'url': self.cta_url
            },
            'ab_test': {
                'enabled': self.is_ab_test,
                'percentage': self.ab_test_percentage
            },
            'stats': {
                'sent': self.total_sent,
                'delivered': self.total_delivered,
                'opened': self.total_opened,
                'clicked': self.total_clicked,
                'bounced': self.total_bounced,
                'unsubscribed': self.total_unsubscribed,
                'open_rate': self.open_rate,
                'click_rate': self.click_rate
            },
            'is_active': self.is_active
        }
