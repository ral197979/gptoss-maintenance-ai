"""
Dynamic Pricing API Routes - v6.7.0
AI-powered pricing suggestions and market analysis
"""

from flask import Blueprint, request, jsonify, current_app
from flask_jwt_extended import jwt_required, get_jwt_identity
from app.models.marketplace_models import db, User
from app.services.dynamic_pricing_service import DynamicPricingEngine

pricing_bp = Blueprint('pricing', __name__, url_prefix='/api/v1/pricing')

# Global pricing engine instance
pricing_engine = DynamicPricingEngine()


@pricing_bp.route('/suggest', methods=['GET'])
@jwt_required()
def suggest_price():
    """
    Get AI-powered price suggestion for coach
    
    Query Params:
        specialty: Specialty to analyze (required)
        current_price: Current hourly rate (optional, uses profile if not provided)
    """
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        # Only coaches can get price suggestions
        if not user or user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        # Get parameters
        specialty = request.args.get('specialty')
        if not specialty:
            return jsonify({'error': 'specialty parameter required'}), 400
        
        current_price = request.args.get('current_price', type=float)
        if not current_price:
            current_price = float(user.hourly_rate) if user.hourly_rate else 100.0
        
        # Get price suggestion
        suggestion = pricing_engine.suggest_price(
            coach_id=current_user_id,
            specialty=specialty,
            current_price=current_price,
            db_session=db.session
        )
        
        return jsonify({
            'success': True,
            'data': suggestion
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error suggesting price: {str(e)}")
        return jsonify({'error': 'Failed to generate price suggestion'}), 500


@pricing_bp.route('/market-analysis/<specialty>', methods=['GET'])
def get_market_analysis(specialty):
    """Get market pricing analysis for a specialty (no auth required)"""
    try:
        market_data = pricing_engine._get_market_data(specialty, db.session)
        
        return jsonify({
            'success': True,
            'data': {
                'specialty': specialty,
                'market': market_data,
                'pricing_recommendations': {
                    'budget': market_data['percentiles']['25'],
                    'standard': market_data['percentiles']['50'],
                    'premium': market_data['percentiles']['75'],
                    'luxury': market_data['percentiles']['90']
                },
                'insights': _generate_market_insights(market_data, specialty)
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting market analysis: {str(e)}")
        return jsonify({'error': 'Failed to get market analysis'}), 500


@pricing_bp.route('/competitive-position', methods=['GET'])
@jwt_required()
def get_competitive_position():
    """Get coach's competitive position in their specialties"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        if not user.specialties:
            return jsonify({'error': 'No specialties configured'}), 400
        
        current_price = float(user.hourly_rate) if user.hourly_rate else 100.0
        
        # Analyze position in each specialty
        positions = []
        for specialty in user.specialties:
            analysis = pricing_engine._analyze_competition(
                coach_id=current_user_id,
                specialty=specialty,
                current_price=current_price,
                db_session=db.session
            )
            
            positions.append({
                'specialty': specialty,
                'analysis': analysis,
                'position': _get_position_description(analysis['percentile'])
            })
        
        return jsonify({
            'success': True,
            'data': {
                'current_price': current_price,
                'positions': positions
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting competitive position: {str(e)}")
        return jsonify({'error': 'Failed to get competitive position'}), 500


@pricing_bp.route('/demand-forecast', methods=['GET'])
@jwt_required()
def get_demand_forecast():
    """Get demand forecast for coach"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        specialty = request.args.get('specialty') or (user.specialties[0] if user.specialties else None)
        if not specialty:
            return jsonify({'error': 'No specialty provided or configured'}), 400
        
        # Get demand metrics
        demand_score = pricing_engine._calculate_demand_score(
            current_user_id, specialty, db.session
        )
        trend = pricing_engine._get_demand_trend(current_user_id, db.session)
        forecast = pricing_engine._forecast_demand(current_user_id, specialty, db.session)
        seasonality = pricing_engine._get_seasonality_factor(specialty)
        
        return jsonify({
            'success': True,
            'data': {
                'specialty': specialty,
                'current_demand': {
                    'score': round(demand_score, 2),
                    'level': _get_demand_level(demand_score),
                    'trend': trend
                },
                'forecast': {
                    'next_month': forecast,
                    'seasonality_factor': round(seasonality, 3),
                    'season': pricing_engine._get_current_season(specialty)
                },
                'recommendations': _generate_demand_recommendations(
                    demand_score, trend, forecast, seasonality
                )
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting demand forecast: {str(e)}")
        return jsonify({'error': 'Failed to get demand forecast'}), 500


@pricing_bp.route('/revenue-simulator', methods=['POST'])
@jwt_required()
def simulate_revenue():
    """
    Simulate revenue impact of price changes
    
    Body:
        {
            "price_scenarios": [50, 75, 100, 125, 150],
            "specialty": "fitness"
        }
    """
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        data = request.get_json()
        price_scenarios = data.get('price_scenarios', [])
        specialty = data.get('specialty') or (user.specialties[0] if user.specialties else None)
        
        if not price_scenarios:
            return jsonify({'error': 'price_scenarios required'}), 400
        
        # Simulate each price point
        simulations = []
        for price in price_scenarios:
            projection = pricing_engine._project_revenue(
                current_user_id, price, db.session
            )
            
            demand_impact = pricing_engine._calculate_demand_score(
                current_user_id, specialty, db.session
            )
            
            simulations.append({
                'price': price,
                'projected_bookings': projection['projected_monthly_bookings'],
                'projected_revenue': projection['projected_monthly_revenue'],
                'demand_score': round(demand_impact, 2)
            })
        
        # Find optimal
        optimal = max(simulations, key=lambda x: x['projected_revenue'])
        
        return jsonify({
            'success': True,
            'data': {
                'simulations': simulations,
                'optimal_price': optimal['price'],
                'optimal_revenue': optimal['projected_revenue']
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error simulating revenue: {str(e)}")
        return jsonify({'error': 'Failed to simulate revenue'}), 500


@pricing_bp.route('/pricing-tiers', methods=['GET'])
@jwt_required()
def get_pricing_tiers():
    """Get suggested pricing tiers for different session lengths"""
    try:
        current_user_id = get_jwt_identity()
        user = User.query.get(current_user_id)
        
        if not user or user.role != 'coach':
            return jsonify({'error': 'Coach access required'}), 403
        
        base_price = float(user.hourly_rate) if user.hourly_rate else 100.0
        tiers = pricing_engine._suggest_pricing_tiers(base_price)
        
        return jsonify({
            'success': True,
            'data': {
                'base_hourly_rate': base_price,
                'tiers': tiers,
                'recommendations': {
                    'short_session': f"Offer 30-min sessions at ${tiers['30_min']}/session",
                    'standard': f"Standard 60-min at ${tiers['60_min']}/hour",
                    'package_deal': f"Sell 10-session package for ${tiers['package_10']} (15% savings)"
                }
            }
        }), 200
        
    except Exception as e:
        current_app.logger.error(f"Error getting pricing tiers: {str(e)}")
        return jsonify({'error': 'Failed to get pricing tiers'}), 500


# Helper functions

def _generate_market_insights(market_data: dict, specialty: str) -> list:
    """Generate insights from market data"""
    insights = []
    
    avg_price = market_data.get('avg_price', 0)
    median_price = market_data.get('median_price', 0)
    sample_size = market_data.get('sample_size', 0)
    
    if sample_size < 5:
        insights.append("Limited market data - price carefully")
    elif sample_size > 50:
        insights.append(f"Robust market with {sample_size} active coaches")
    
    price_range = market_data.get('max_price', 0) - market_data.get('min_price', 0)
    if price_range > 200:
        insights.append("Wide price variation - differentiation opportunities exist")
    
    if avg_price > median_price * 1.2:
        insights.append("Market has high-end premium coaches pulling average up")
    
    return insights


def _get_position_description(percentile: float) -> str:
    """Convert percentile to position description"""
    if percentile >= 75:
        return "Premium pricing (top 25%)"
    elif percentile >= 50:
        return "Above average pricing"
    elif percentile >= 25:
        return "Competitive pricing"
    else:
        return "Budget-friendly pricing"


def _get_demand_level(score: float) -> str:
    """Convert demand score to level"""
    if score >= 75:
        return "high"
    elif score >= 50:
        return "moderate"
    elif score >= 25:
        return "low"
    else:
        return "very_low"


def _generate_demand_recommendations(
    score: float,
    trend: str,
    forecast: str,
    seasonality: float
) -> list:
    """Generate demand-based recommendations"""
    recommendations = []
    
    if score >= 75 and trend == 'increasing':
        recommendations.append("High demand - consider raising prices by 10-15%")
    elif score < 30 and trend == 'decreasing':
        recommendations.append("Low demand - consider promotional pricing or package deals")
    
    if forecast == 'high' and seasonality > 1.1:
        recommendations.append("Peak season approaching - prepare capacity and consider premium pricing")
    elif forecast == 'low' and seasonality < 0.9:
        recommendations.append("Off-season ahead - plan marketing campaigns and special offers")
    
    if trend == 'stable':
        recommendations.append("Stable demand - maintain current pricing strategy")
    
    return recommendations if recommendations else ["Monitor market conditions and adjust as needed"]
