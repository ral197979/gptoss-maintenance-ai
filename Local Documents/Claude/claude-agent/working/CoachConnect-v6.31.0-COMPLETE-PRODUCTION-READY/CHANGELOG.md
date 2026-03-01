# Changelog

## [1.0.0] - 2026-03-01
### Added
- Production-ready release
- Full-stack coaching marketplace: Flask backend + React 18 frontend
- JWT authentication with refresh tokens, email verification, password reset
- Password strength validation (8+ chars, uppercase, lowercase, digit)
- Coach listings with search, filtering, and booking
- Stripe Connect integration for payments and coach payouts
- Multi-gateway payment processing with smart gateway selection
- Real-time WebSocket messaging via Socket.IO
- Admin panel with user management, analytics, content moderation
- Internationalization (English, Spanish) via i18next
- Capacitor mobile support for iOS and Android
- Push notifications (VAPID web push + Firebase)
- Google Calendar and Outlook calendar sync
- Zoom video integration
- AI chatbot support (OpenAI)
- File sharing and video recording
- Referral program and promo codes
- Progress tracking and goal setting
- Offline sync support
- Sentry error tracking integration
- Rate limiting and CORS security
- Email service (SMTP) for verification, password reset, booking confirmations
- CHANGELOG.md for version tracking
- .gitignore for sensitive files and build artifacts
- tailwind.config.js and postcss.config.js for frontend build
- .env.example files for backend and frontend

### Fixed
- AuthContext: removed undefined setToken/setRefreshToken calls that crashed logout
- AuthContext: removed dead code (unused storage abstraction functions)
- PromoCodeEngine: fixed syntax error (space in parameter name)
- HomePage: fixed JSX parse errors from escaped quotes
- Email service: replaced commented-out Flask-Mail with working smtplib implementation
- Backend login/register: now returns refresh_token as expected by frontend
- Backend error handlers: no longer expose internal errors via str(e)
- Backend CORS: restricted in production when ALLOWED_ORIGINS not set
- Backend secrets: required in production (RuntimeError if missing)
- Backend request logging: changed from INFO to DEBUG to reduce noise
- payment_gateway_routes.py: removed imports from nonexistent app.extensions module
- Frontend index.html: fixed title, added manifest link and Inter font
- Frontend App.jsx: removed dark mode classes per design directive
- Health check endpoint: returns actual APP_VERSION
- run.py: uses APP_VERSION from app module instead of hardcoded string
- Removed 139+ console.log/error/warn debug statements from frontend

### Changed
- Version normalized to 1.0.0 across all config files
- HomePage redesigned from marketing hero to professional left-aligned layout
- README.md cleaned up for professional documentation standards
- i18n supportedLanguages: removed flag emojis per design directive
- Backend run.py: replaced print/emoji output with proper logging
- APP_VERSION constant centralized in backend __init__.py
