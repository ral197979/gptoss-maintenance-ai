#!/usr/bin/env python3
"""
CoachConnect Backend - Application Entry Point
"""

import os
import sys
import logging
from app import create_app

logger = logging.getLogger(__name__)

app = create_app(config_name=os.getenv('FLASK_ENV', 'development'))

if __name__ == '__main__':
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('DEBUG', 'False').lower() == 'true'
    env = os.getenv('FLASK_ENV', 'development')

    from app import APP_VERSION
    logger.info(f"CoachConnect Backend v{APP_VERSION}")
    logger.info(f"Starting on http://{host}:{port} [env={env}, debug={debug}]")

    try:
        app.run(host=host, port=port, debug=debug, threaded=True)
    except KeyboardInterrupt:
        logger.info("Server stopped")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)
