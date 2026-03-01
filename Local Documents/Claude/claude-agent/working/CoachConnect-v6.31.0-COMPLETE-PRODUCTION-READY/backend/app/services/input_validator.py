"""Input Validator - v6.2.0"""
import re
import bleach
from typing import Optional

class InputValidator:
    def validate_email(self, email: str) -> str:
        pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if not re.match(pattern, email):
            raise ValueError("Invalid email")
        return email.lower()
    
    def sanitize_html(self, html: str) -> str:
        return bleach.clean(html)

input_validator = InputValidator()
