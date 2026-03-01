#!/usr/bin/env python3
"""
CoachConnect Backend - Application Entry Point
Version: 6.31.0

This is the main entry point for running the CoachConnect Flask application.
"""

import os
import sys
from app import create_app

# Create the Flask application
app = create_app(config_name=os.getenv('FLASK_ENV', 'development'))

if __name__ == '__main__':
    # Get configuration from environment variables
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('DEBUG', 'False').lower() == 'true'
    
    print(f"CoachConnect Backend v1.0.0")
    print(f"  Server:      http://{host}:{port}")
    print(f"  Debug:       {debug}")
    print(f"  Environment: {os.getenv('FLASK_ENV', 'development')}")
    print()

    try:
        app.run(
            host=host,
            port=port,
            debug=debug,
            threaded=True
        )
    except KeyboardInterrupt:
        print("\nServer stopped.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError starting server: {e}")
        sys.exit(1)
