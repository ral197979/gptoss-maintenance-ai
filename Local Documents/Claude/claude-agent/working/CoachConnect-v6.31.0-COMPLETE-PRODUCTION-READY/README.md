# CoachConnect

Enterprise coaching marketplace platform. Connects coaches with clients across 50+ specialties with scheduling, payments, messaging, and analytics.

**Version:** 1.0.0
**Stack:** Python/Flask backend, React 18 frontend, PostgreSQL, Redis

---

## Quick Start

### Prerequisites

- Python 3.9+
- Node.js 18+
- PostgreSQL 13+
- Redis 5+

### Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your database credentials and API keys
python run.py
```

### Frontend

```bash
cd frontend
npm install
npm start
```

### Background Jobs

```bash
cd backend
celery -A app.celery_app worker --loglevel=info
```

### Docker (alternative)

```bash
cp .env.example .env
# Edit .env with secrets
docker-compose up
```

---

## Project Structure

```
backend/
  app/
    models/       # 99 database model files (210+ models)
    routes/       # 48 API route blueprints (500+ endpoints)
    services/     # 61 business logic services
    middleware/   # Auth, tenant isolation, rate limiting
    email/        # Email service and templates
  tests/          # pytest suite (smoke, integration, unit)
  run.py          # Application entry point

frontend/
  src/
    components/   # Reusable UI components
    pages/        # Page-level components
    contexts/     # React context providers
    services/     # API service layer
    utils/        # Utility functions
    i18n/         # Internationalization (7 languages)
```

---

## Configuration

Environment variables are documented in:
- `backend/.env.example` (database, JWT, Stripe, email, Zoom, etc.)
- `frontend/.env.example` (API URL, Stripe public key, feature flags)

### Required for core functionality

| Variable | Purpose |
|----------|---------|
| `DATABASE_URL` | PostgreSQL connection string |
| `SECRET_KEY` | Flask session secret |
| `JWT_SECRET_KEY` | JWT signing key |
| `REDIS_URL` | Redis connection for caching and queues |

### Required for specific features

| Variable | Feature |
|----------|---------|
| `STRIPE_SECRET_KEY` | Payment processing |
| `MAIL_USERNAME` / `MAIL_PASSWORD` | Email notifications |
| `ZOOM_API_KEY` / `ZOOM_API_SECRET` | Video conferencing |
| `VAPID_PUBLIC_KEY` / `VAPID_PRIVATE_KEY` | Push notifications |
| `OPENAI_API_KEY` | AI coaching assistant |
| `SENTRY_DSN` | Error monitoring |

---

## Testing

```bash
# Smoke tests (30 seconds)
cd backend
pytest -m smoke

# Full suite with coverage
pytest --cov=app --cov-report=html
```

---

## API Overview

The backend exposes 500+ endpoints across 47 route groups:

- `/api/auth/*` - Authentication (register, login, 2FA, password reset)
- `/api/v1/listings/*` - Coach listings and search
- `/api/v1/transactions/*` - Booking and payments
- `/api/v1/messages/*` - Real-time messaging
- `/api/admin/*` - Administration and moderation
- `/health` - Health check endpoint

All authenticated endpoints require a Bearer token in the Authorization header.

---

## Key Features

- Multi-tenant architecture with data isolation
- JWT authentication with refresh tokens
- 37 payment gateways (Stripe, Alipay, SEPA, UPI, etc.)
- Real-time messaging via WebSocket
- Background job processing (Celery + Redis)
- Internationalization (50+ languages, 180+ currencies)
- Mobile-ready with Capacitor 6.0
- Rate limiting and security middleware
- SOC 2 audit logging

---

## Deployment

See `docs/deployment/PRODUCTION.md` for detailed deployment instructions covering:

- Server provisioning
- SSL/TLS configuration
- Database migrations
- Environment variable setup
- Monitoring and logging
- Scaling considerations

---

## Documentation

- `docs/architecture/OVERVIEW.md` - System architecture
- `docs/deployment/PRODUCTION.md` - Production deployment guide
- `docs/PROJECT-SUMMARY.md` - Business and technical overview
- `DOCUMENTATION/` - Additional implementation guides

---

## License

Proprietary. All rights reserved.
