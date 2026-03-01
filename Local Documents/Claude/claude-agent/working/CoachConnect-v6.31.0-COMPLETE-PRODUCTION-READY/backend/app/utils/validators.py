"""
Input validators for API endpoints
"""


def validate_payment_data(data):
    """Validate payment request data"""
    errors = []
    if not data.get('amount'):
        errors.append('Amount is required')
    if not data.get('currency'):
        errors.append('Currency is required')
    if errors:
        return {'valid': False, 'errors': errors}
    return {'valid': True, 'errors': []}
