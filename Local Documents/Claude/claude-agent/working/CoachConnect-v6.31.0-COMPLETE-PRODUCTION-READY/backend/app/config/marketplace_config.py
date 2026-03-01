"""
Marketplace Template - Configuration System
Version: 1.0.0

This configuration system allows you to create ANY type of marketplace by simply
modifying the settings below. No code changes required for basic customization.

Supported Marketplace Types:
- service: Service marketplaces (TaskRabbit, Thumbtack, SwiftFix)
- rental: Rental marketplaces (Airbnb, Vrbo)
- product: Product marketplaces (Etsy, eBay)
- gig: Freelance/gig marketplaces (Fiverr, Upwork)
- food: Food delivery (DoorDash, UberEats)
- transport: Transportation (Uber, Lyft)
- staffing: Staffing marketplaces (Hired, Indeed)
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
import os


class MarketplaceType(Enum):
    """Supported marketplace types"""
    SERVICE = "service"
    RENTAL = "rental"
    PRODUCT = "product"
    GIG = "gig"
    FOOD = "food"
    TRANSPORT = "transport"
    STAFFING = "staffing"


class PaymentModel(Enum):
    """Payment processing models"""
    DIRECT = "direct"  # Direct payment to provider
    ESCROW = "escrow"  # Platform holds funds until completion
    SUBSCRIPTION = "subscription"  # Subscription-based access
    COMMISSION = "commission"  # Platform takes percentage
    HYBRID = "hybrid"  # Multiple models


class PricingModel(Enum):
    """Pricing structures"""
    FIXED = "fixed"  # Fixed price per item/service
    HOURLY = "hourly"  # Hourly rate
    DAILY = "daily"  # Daily rate
    PROJECT = "project"  # Project-based pricing
    NEGOTIABLE = "negotiable"  # Price negotiation
    AUCTION = "auction"  # Auction-style
    DYNAMIC = "dynamic"  # Dynamic pricing (surge, etc.)


@dataclass
class MarketplaceConfig:
    """Main marketplace configuration"""
    
    # ===== BASIC SETTINGS =====
    marketplace_type: MarketplaceType = MarketplaceType.SERVICE
    marketplace_name: str = "My Marketplace"
    marketplace_tagline: str = "Connect with the best providers"
    marketplace_description: str = "A platform connecting customers with service providers"
    
    # ===== BUSINESS MODEL =====
    payment_model: PaymentModel = PaymentModel.COMMISSION
    pricing_model: PricingModel = PricingModel.HOURLY
    commission_rate: float = 0.15  # Platform commission (0.15 = 15%)
    enable_tips: bool = True
    enable_cancellation_fee: bool = True
    cancellation_fee_rate: float = 0.10  # 10% cancellation fee
    
    # ===== FEATURES =====
    enable_booking: bool = True
    enable_instant_booking: bool = True
    enable_messaging: bool = True
    enable_reviews: bool = True
    enable_favorites: bool = True
    enable_search: bool = True
    enable_filters: bool = True
    enable_geolocation: bool = True
    enable_notifications: bool = True
    enable_ai_matching: bool = True
    enable_calendar: bool = True
    enable_multi_language: bool = False
    enable_multi_currency: bool = False
    
    # ===== USER ROLES =====
    customer_role_name: str = "Customer"
    provider_role_name: str = "Provider"
    admin_role_name: str = "Admin"
    enable_provider_verification: bool = True
    enable_background_check: bool = False
    
    # ===== LISTING/ITEM TERMINOLOGY =====
    # Customize what providers offer
    listing_singular: str = "Service"  # "Service", "Product", "Rental", "Gig"
    listing_plural: str = "Services"
    category_singular: str = "Category"
    category_plural: str = "Categories"
    
    # ===== BOOKING/TRANSACTION TERMINOLOGY =====
    transaction_name: str = "Booking"  # "Booking", "Order", "Purchase", "Hire"
    
    # ===== SEARCH & DISCOVERY =====
    enable_featured_listings: bool = True
    enable_promoted_listings: bool = True
    search_radius_miles: int = 25
    default_results_per_page: int = 20
    
    # ===== TIME & SCHEDULING =====
    enable_scheduling: bool = True
    min_booking_notice_hours: int = 4
    max_booking_advance_days: int = 90
    default_booking_duration_minutes: int = 60
    enable_recurring_bookings: bool = True
    
    # ===== PROVIDER SETTINGS =====
    require_provider_license: bool = False
    require_provider_insurance: bool = False
    min_provider_age: int = 18
    enable_provider_teams: bool = False
    enable_provider_availability_calendar: bool = True
    
    # ===== PAYMENT SETTINGS =====
    supported_payment_methods: List[str] = field(default_factory=lambda: [
        "credit_card", "debit_card", "paypal", "apple_pay", "google_pay"
    ])
    currency: str = "USD"
    enable_refunds: bool = True
    refund_window_days: int = 7
    
    # ===== REVIEW SYSTEM =====
    review_rating_scale: int = 5  # 1-5 stars
    enable_provider_response: bool = True
    require_verified_review: bool = True  # Only after completed transaction
    min_review_length: int = 10
    
    # ===== AI AGENT INTEGRATION =====
    enable_ai_agents: bool = True
    ai_matching_enabled: bool = True
    ai_pricing_suggestions: bool = True
    ai_fraud_detection: bool = True
    ai_customer_support: bool = True
    
    # ===== ANALYTICS & REPORTING =====
    enable_analytics_dashboard: bool = True
    enable_provider_earnings_report: bool = True
    enable_customer_spending_report: bool = True
    
    # ===== COMPLIANCE & LEGAL =====
    require_terms_acceptance: bool = True
    require_privacy_policy_acceptance: bool = True
    enable_data_export: bool = True  # GDPR compliance
    data_retention_days: int = 2555  # 7 years
    
    # ===== CUSTOMIZATION =====
    primary_color: str = "#6366f1"  # Indigo
    secondary_color: str = "#10b981"  # Green
    brand_logo_url: str = "/assets/logo.png"
    custom_css_enabled: bool = False
    
    # ===== API & INTEGRATIONS =====
    enable_public_api: bool = True
    enable_webhooks: bool = True
    enable_mcp_server: bool = True  # Model Context Protocol
    api_rate_limit_per_hour: int = 1000
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            'marketplace_type': self.marketplace_type.value,
            'marketplace_name': self.marketplace_name,
            'marketplace_tagline': self.marketplace_tagline,
            'marketplace_description': self.marketplace_description,
            'payment_model': self.payment_model.value,
            'pricing_model': self.pricing_model.value,
            'commission_rate': self.commission_rate,
            'enable_booking': self.enable_booking,
            'enable_messaging': self.enable_messaging,
            'enable_reviews': self.enable_reviews,
            'enable_ai_agents': self.enable_ai_agents,
            'customer_role_name': self.customer_role_name,
            'provider_role_name': self.provider_role_name,
            'listing_singular': self.listing_singular,
            'listing_plural': self.listing_plural,
            'transaction_name': self.transaction_name,
            'primary_color': self.primary_color,
            'secondary_color': self.secondary_color,
        }


# ===== PRE-CONFIGURED MARKETPLACE TEMPLATES =====

def get_service_marketplace_config() -> MarketplaceConfig:
    """Configuration for service marketplaces (like TaskRabbit, Thumbtack)"""
    return MarketplaceConfig(
        marketplace_type=MarketplaceType.SERVICE,
        marketplace_name="ServiceConnect",
        marketplace_tagline="Find trusted professionals for any task",
        listing_singular="Service",
        listing_plural="Services",
        transaction_name="Booking",
        payment_model=PaymentModel.COMMISSION,
        pricing_model=PricingModel.HOURLY,
        commission_rate=0.15,
        enable_instant_booking=True,
        enable_scheduling=True,
        require_provider_verification=True,
    )


def get_rental_marketplace_config() -> MarketplaceConfig:
    """Configuration for rental marketplaces (like Airbnb)"""
    return MarketplaceConfig(
        marketplace_type=MarketplaceType.RENTAL,
        marketplace_name="StayFinder",
        marketplace_tagline="Book unique places to stay",
        listing_singular="Property",
        listing_plural="Properties",
        transaction_name="Reservation",
        payment_model=PaymentModel.ESCROW,
        pricing_model=PricingModel.DAILY,
        commission_rate=0.12,
        enable_instant_booking=True,
        enable_calendar=True,
        min_booking_notice_hours=24,
        enable_cancellation_fee=True,
        cancellation_fee_rate=0.20,
    )


def get_product_marketplace_config() -> MarketplaceConfig:
    """Configuration for product marketplaces (like Etsy)"""
    return MarketplaceConfig(
        marketplace_type=MarketplaceType.PRODUCT,
        marketplace_name="ShopLocal",
        marketplace_tagline="Discover unique handmade products",
        listing_singular="Product",
        listing_plural="Products",
        transaction_name="Order",
        payment_model=PaymentModel.COMMISSION,
        pricing_model=PricingModel.FIXED,
        commission_rate=0.05,
        enable_instant_booking=False,
        enable_scheduling=False,
        enable_reviews=True,
        enable_favorites=True,
    )


def get_gig_marketplace_config() -> MarketplaceConfig:
    """Configuration for gig/freelance marketplaces (like Fiverr, Upwork)"""
    return MarketplaceConfig(
        marketplace_type=MarketplaceType.GIG,
        marketplace_name="GigMarket",
        marketplace_tagline="Hire freelancers for any project",
        listing_singular="Gig",
        listing_plural="Gigs",
        transaction_name="Order",
        payment_model=PaymentModel.ESCROW,
        pricing_model=PricingModel.PROJECT,
        commission_rate=0.20,
        enable_instant_booking=False,
        enable_messaging=True,
        enable_reviews=True,
        require_provider_verification=True,
    )


def get_food_delivery_config() -> MarketplaceConfig:
    """Configuration for food delivery marketplaces (like DoorDash)"""
    return MarketplaceConfig(
        marketplace_type=MarketplaceType.FOOD,
        marketplace_name="QuickEats",
        marketplace_tagline="Food delivery from your favorite restaurants",
        listing_singular="Restaurant",
        listing_plural="Restaurants",
        transaction_name="Order",
        payment_model=PaymentModel.COMMISSION,
        pricing_model=PricingModel.FIXED,
        commission_rate=0.25,
        enable_instant_booking=True,
        enable_scheduling=False,
        enable_geolocation=True,
        min_booking_notice_hours=0,
        enable_tips=True,
    )


def get_transport_marketplace_config() -> MarketplaceConfig:
    """Configuration for transportation marketplaces (like Uber, Lyft)"""
    return MarketplaceConfig(
        marketplace_type=MarketplaceType.TRANSPORT,
        marketplace_name="RideShare",
        marketplace_tagline="Get a ride in minutes",
        listing_singular="Ride",
        listing_plural="Rides",
        transaction_name="Trip",
        payment_model=PaymentModel.COMMISSION,
        pricing_model=PricingModel.DYNAMIC,
        commission_rate=0.25,
        enable_instant_booking=True,
        enable_scheduling=True,
        enable_geolocation=True,
        enable_ai_matching=True,
        min_booking_notice_hours=0,
        require_provider_verification=True,
        require_background_check=True,
    )


def get_staffing_marketplace_config() -> MarketplaceConfig:
    """Configuration for staffing marketplaces (like Hired, Indeed)"""
    return MarketplaceConfig(
        marketplace_type=MarketplaceType.STAFFING,
        marketplace_name="StaffConnect",
        marketplace_tagline="Find qualified staff for any shift",
        listing_singular="Position",
        listing_plural="Positions",
        transaction_name="Booking",
        payment_model=PaymentModel.COMMISSION,
        pricing_model=PricingModel.HOURLY,
        commission_rate=0.10,
        enable_instant_booking=False,
        enable_scheduling=True,
        enable_calendar=True,
        require_provider_verification=True,
        require_background_check=True,
        min_provider_age=18,
    )


# ===== LOAD CONFIG FROM ENVIRONMENT =====

def load_marketplace_config() -> MarketplaceConfig:
    """Load marketplace configuration from environment or use default"""
    
    marketplace_type = os.getenv('MARKETPLACE_TYPE', 'service').lower()
    
    # Load pre-configured template based on type
    if marketplace_type == 'rental':
        config = get_rental_marketplace_config()
    elif marketplace_type == 'product':
        config = get_product_marketplace_config()
    elif marketplace_type == 'gig':
        config = get_gig_marketplace_config()
    elif marketplace_type == 'food':
        config = get_food_delivery_config()
    elif marketplace_type == 'transport':
        config = get_transport_marketplace_config()
    elif marketplace_type == 'staffing':
        config = get_staffing_marketplace_config()
    else:
        config = get_service_marketplace_config()
    
    # Override with environment variables if provided
    if os.getenv('MARKETPLACE_NAME'):
        config.marketplace_name = os.getenv('MARKETPLACE_NAME')
    if os.getenv('COMMISSION_RATE'):
        config.commission_rate = float(os.getenv('COMMISSION_RATE'))
    if os.getenv('PRIMARY_COLOR'):
        config.primary_color = os.getenv('PRIMARY_COLOR')
    
    return config


# Export default configuration
marketplace_config = load_marketplace_config()
