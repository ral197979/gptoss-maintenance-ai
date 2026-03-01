# CoachConnect

A full-stack coaching marketplace platform. Connects coaches with clients for session booking, payments, messaging, and progress tracking.

**Version:** 1.0.0
**Stack:** Flask (Python) + React 18 + PostgreSQL + Redis

---

## Quick Start

### Prerequisites

- Python 3.9+
- Node.js 18+
- PostgreSQL 13+
- Redis 6+

### Backend

```bash
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # Edit with your credentials
flask db upgrade
python run.py
```

### Frontend

```bash
cd frontend
npm install
cp .env.example .env   # Edit API URL
npm start
```

### Background Jobs (optional)

```bash
cd backend
celery -A app.celery_app worker --loglevel=info
```

---

## Project Structure

```
backend/
  app/
    routes/        # 47 API blueprint modules
    models/        # SQLAlchemy models
    services/      # Business logic
    email/         # Email templates and service
    middleware/     # Auth, tenant isolation, rate limiting
    config/        # App configuration
  migrations/      # Alembic database migrations
  tests/           # pytest test suite
  requirements.txt
  run.py           # Entry point

frontend/
  src/
    pages/         # Route-level components
    components/    # Reusable UI components
    contexts/      # React context providers (Auth, WebSocket, etc.)
    services/      # API client modules
    utils/         # Utility functions
    i18n/          # Internationalization (EN, ES)
    styles/        # Tailwind CSS
  public/
  package.json
```

---

## Environment Variables

### Backend (`backend/.env`)

| Variable | Required | Description |
|----------|----------|-------------|
| `SECRET_KEY` | Yes (prod) | Flask secret key |
| `JWT_SECRET_KEY` | Yes (prod) | JWT signing key |
| `DATABASE_URL` | Yes | PostgreSQL connection string |
| `REDIS_URL` | No | Redis URL (default: localhost:6379) |
| `SMTP_SERVER` | For email | SMTP host |
| `SMTP_PORT` | For email | SMTP port |
| `SMTP_USERNAME` | For email | SMTP user |
| `SMTP_PASSWORD` | For email | SMTP password |
| `STRIPE_SECRET_KEY` | For payments | Stripe API key |
| `STRIPE_WEBHOOK_SECRET` | For payments | Webhook verification |
| `ALLOWED_ORIGINS` | Recommended | CORS allowed origins (comma-separated) |
| `SENTRY_DSN` | Optional | Error tracking |
| `FRONTEND_URL` | Optional | Frontend URL for email links |

### Frontend (`frontend/.env`)

| Variable | Required | Description |
|----------|----------|-------------|
| `REACT_APP_API_URL` | Yes | Backend API URL |
| `REACT_APP_STRIPE_PUBLISHABLE_KEY` | For payments | Stripe public key |

See `backend/.env.example` and `frontend/.env.example` for complete lists.

---

## Key Features

- **Authentication**: JWT with refresh tokens, email verification, password reset
- **Coach Listings**: Create, search, filter, and book coaching sessions
- **Payments**: Stripe integration with Connect for coach payouts
- **Messaging**: Real-time WebSocket-based conversations
- **Admin Panel**: User management, analytics, content moderation
- **Multi-language**: English and Spanish (i18next)
- **Mobile**: Capacitor-ready for iOS/Android builds

---

## Testing

```bash
cd backend
pytest                          # Full suite
pytest -m smoke                 # Smoke tests only
pytest --cov=app --cov-report=html  # With coverage
```

---

## Deployment

1. Set all required environment variables
2. Run database migrations: `flask db upgrade`
3. Build frontend: `cd frontend && npm run build`
4. Serve backend with gunicorn: `gunicorn -w 4 -b 0.0.0.0:5000 run:app`
5. Serve frontend build with nginx or similar
6. Start Celery worker for background jobs

See `DOCUMENTATION/PRODUCTION-READINESS-ASSESSMENT.md` for detailed deployment guide.

---

## Documentation

Additional guides in `/DOCUMENTATION/`:

- `IMPLEMENTATION-GUIDE.md` — Setup walkthrough
- `PRODUCTION-READINESS-ASSESSMENT.md` — Deployment checklist
- `MOBILE-DEPLOYMENT-READINESS.md` — iOS/Android build guide
- `PLATFORM-CAPABILITIES-REPORT.md` — Full feature list

---

## License

Proprietary. All rights reserved.
