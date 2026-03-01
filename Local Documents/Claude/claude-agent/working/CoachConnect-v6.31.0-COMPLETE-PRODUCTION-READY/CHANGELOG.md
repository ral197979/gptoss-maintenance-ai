# Changelog

## [1.0.0] - 2026-03-01
### Added
- Production-ready release
- CHANGELOG.md for version tracking
- .gitignore to exclude sensitive files and build artifacts
- tailwind.config.js and postcss.config.js for frontend build
- Password strength validation on registration (min 8 chars, upper/lower/digit)
- Refresh token support in login and register endpoints

### Fixed
- Email service: replaced commented-out Flask-Mail with working smtplib implementation
- AuthContext: removed undefined setToken/setRefreshToken calls that crashed logout
- AuthContext: removed dead code (unused storage abstraction functions)
- Auth routes: stopped exposing internal error details via str(e) in responses
- Backend login/register: now returns refresh_token as expected by frontend
- payment_gateway_routes.py: removed imports from nonexistent app.extensions module
- Backend __init__.py: secrets now required in production (RuntimeError if missing)
- Backend __init__.py: CORS restricted in production when ALLOWED_ORIGINS not set
- Backend __init__.py: request logging changed from INFO to DEBUG to reduce noise
- Backend run.py: replaced print/emoji output with proper logging
- Frontend index.html: fixed title, added manifest link and Inter font
- Frontend HomePage: redesigned from marketing hero to professional left-aligned layout
- Health check endpoint: returns correct version 1.0.0
- Removed 174+ console.log/error/warn statements from frontend production code

### Changed
- Version set to 1.0.0 for production release (was 6.31.0/4.0.0/1.0.0 inconsistently)
- README.md cleaned up for professional documentation standards
