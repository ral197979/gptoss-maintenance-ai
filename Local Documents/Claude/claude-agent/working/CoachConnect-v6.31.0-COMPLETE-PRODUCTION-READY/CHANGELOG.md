# Changelog

## [1.0.0] - 2026-03-01
### Added
- Production readiness audit and comprehensive TODO tracking
- .gitignore for dependency, build, and environment file exclusion
- tailwind.config.js and postcss.config.js for frontend build
- CHANGELOG.md for version tracking
- docker-compose.yml for containerized deployment
- Email verification and password reset templates
- Mobile menu content in Navbar component
- Refresh token support in login and register API responses

### Fixed
- Broken User model imports across 10 route files (app.models.user did not exist)
- Circular `from app import db` imports in 12 route files
- AuthContext logout crash from undefined setToken/setRefreshToken calls
- HomePage redesigned to comply with UI design directive (removed marketing hero)
- LoginPage replaced missing lucide-react dependency with react-icons
- Navbar mobile menu now renders navigation links when toggled
- index.html updated with correct title and meta description
- run.py removed emojis from production output
- Version consistency across package.json, backend, and health endpoint
- Console.error/log statements replaced with proper error handling
- README.md rewritten without emojis, compliant with design directive

### Changed
- Version standardized to 1.0.0 across all configuration files
- Package name updated from coachconnect-mobile to coachconnect

### Removed
- Dead code in AuthContext (unused getStoredAuth/setStoredAuth functions)
- console.log/error statements from production code paths
