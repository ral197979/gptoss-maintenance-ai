# CoachConnect v6.31.0

A full-stack coaching marketplace platform built with Flask (Python) and React.js.

## Prerequisites

- Python 3.9+
- Node.js 18+
- PostgreSQL 14+ (or SQLite for development)
- Redis (optional, for caching and rate limiting)

## Quick Start

### Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env       # Edit with your credentials
python run.py
```

The API starts on `http://localhost:5000`. A health check is available at `/health`.

### Frontend

```bash
cd frontend
npm install
cp .env.example .env       # Edit with your API URL
npm start
```

The app starts on `http://localhost:3000`.

## Project Structure

```
backend/
  app/
    models/        210+ SQLAlchemy models
    routes/        47 blueprint route groups (500+ endpoints)
    services/      Business logic services
    email/         Email service (SMTP)
    config/        Marketplace configuration
  tests/           Pytest test suite
  run.py           Application entry point
  requirements.txt

frontend/
  public/          Static assets, manifest, service worker
  src/
    components/    Reusable UI components
    contexts/      React contexts (auth, analytics, i18n, etc.)
    pages/         Page-level components (lazy-loaded)
    services/      API client services
    utils/         Utility functions
  package.json
```

## Configuration

All configuration is managed through environment variables. See:

- `backend/.env.example` — Backend configuration (database, JWT, Stripe, email, etc.)
- `frontend/.env.example` — Frontend configuration (API URL, Stripe public key, Firebase, etc.)

### Required for Production

| Variable | Description |
|----------|-------------|
| `SECRET_KEY` | Flask secret key |
| `JWT_SECRET_KEY` | JWT signing key |
| `DATABASE_URL` | PostgreSQL connection string |
| `ALLOWED_ORIGINS` | CORS allowed origins (comma-separated) |
| `STRIPE_SECRET_KEY` | Stripe payment processing |

## Testing

```bash
cd backend
pytest                           # Full test suite
pytest -m smoke                  # Smoke tests only
pytest --cov=app --cov-report=html  # With coverage report
```

## Building for Production

### Frontend

```bash
cd frontend
npm run build
```

The production build is output to `frontend/build/`.

### Backend

Set the following environment variables for production:

```bash
FLASK_ENV=production
SECRET_KEY=<random-secret>
JWT_SECRET_KEY=<random-jwt-secret>
DATABASE_URL=postgresql://user:pass@host:5432/coachconnect
ALLOWED_ORIGINS=https://your-domain.com
```

## Key Features

- User registration and authentication (JWT with refresh tokens)
- Coach profiles and service listings
- Session booking and scheduling
- Real-time messaging (WebSocket)
- Payment processing (Stripe Connect)
- Progress tracking and goal setting
- Admin dashboard and analytics
- Multi-language support (i18n)
- Push notifications (Web Push / Firebase)
- Mobile-responsive design (PWA-ready)

## Security

- JWT authentication with 1-hour access tokens and 30-day refresh tokens
- Rate limiting (1000/hour, 100/minute per IP)
- Security headers (X-Content-Type-Options, X-Frame-Options, X-XSS-Protection, HSTS)
- CORS configuration with explicit origin allowlist in production
- Bcrypt password hashing
- Multi-tenant data isolation

## License

Proprietary. All rights reserved.
