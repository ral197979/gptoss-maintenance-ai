# CoachConnect - Production Deployment Guide

**Version**: 6.31.0  
**Last Updated**: January 27, 2026

---

## Prerequisites

### System Requirements

**Minimum Requirements**:
- 2 CPU cores
- 4 GB RAM
- 50 GB SSD storage
- Ubuntu 20.04+ / Debian 11+ / CentOS 8+

**Recommended for Production**:
- 4+ CPU cores
- 8+ GB RAM
- 100+ GB SSD storage
- Load balancer (for multi-server)

### Required Software

- Docker 20.10+
- Docker Compose 2.0+
- PostgreSQL 13+ (or managed database)
- Redis 6+ (or managed cache)
- Nginx (or managed load balancer)

---

## Quick Start (Docker Compose)

### 1. Clone & Configure

```bash
# Navigate to project directory
cd CoachConnect-CLEAN

# Copy environment files
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env

# Edit environment variables
nano backend/.env
nano frontend/.env
```

### 2. Configure Environment

**Backend (.env)**:
```bash
# Database
DATABASE_URL=postgresql://user:password@postgres:5432/coachconnect

# Redis
REDIS_URL=redis://redis:6379/0

# Security
SECRET_KEY=your-super-secret-key-change-this
JWT_SECRET_KEY=your-jwt-secret-key-change-this

# API Keys
STRIPE_SECRET_KEY=sk_live_...
STRIPE_PUBLISHABLE_KEY=pk_live_...
OPENAI_API_KEY=sk-...
SENDGRID_API_KEY=SG...
TWILIO_ACCOUNT_SID=AC...
TWILIO_AUTH_TOKEN=...

# Domain
DOMAIN=coachconnect.io
API_URL=https://api.coachconnect.io
FRONTEND_URL=https://coachconnect.io
```

**Frontend (.env)**:
```bash
REACT_APP_API_URL=https://api.coachconnect.io
REACT_APP_STRIPE_PUBLISHABLE_KEY=pk_live_...
REACT_APP_GOOGLE_MAPS_KEY=...
```

### 3. Deploy with Docker

```bash
# Build and start all services
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f
```

### 4. Initialize Database

```bash
# Run database migrations
docker-compose exec backend flask db upgrade

# Create admin user
docker-compose exec backend flask create-admin
```

### 5. SSL Setup (Let's Encrypt)

```bash
# Install Certbot
sudo apt-get install certbot python3-certbot-nginx

# Obtain SSL certificate
sudo certbot --nginx -d coachconnect.io -d www.coachconnect.io -d api.coachconnect.io

# Auto-renewal (add to cron)
sudo crontab -e
0 0 * * * certbot renew --quiet
```

---

## Manual Deployment (Without Docker)

### 1. Install Dependencies

```bash
# Update system
sudo apt-get update && sudo apt-get upgrade -y

# Install PostgreSQL
sudo apt-get install postgresql postgresql-contrib

# Install Redis
sudo apt-get install redis-server

# Install Python
sudo apt-get install python3.9 python3-pip python3-venv

# Install Node.js
curl -fsSL https://deb.nodesource.com/setup_18.x | sudo -E bash -
sudo apt-get install -y nodejs

# Install Nginx
sudo apt-get install nginx
```

### 2. Setup Database

```bash
# Create database and user
sudo -u postgres psql
CREATE DATABASE coachconnect;
CREATE USER coachconnect WITH PASSWORD 'your_password';
GRANT ALL PRIVILEGES ON DATABASE coachconnect TO coachconnect;
\q
```

### 3. Setup Backend

```bash
cd backend

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Setup environment
cp .env.example .env
nano .env

# Run migrations
flask db upgrade

# Create admin user
flask create-admin
```

### 4. Setup Gunicorn (Production Server)

```bash
# Install Gunicorn
pip install gunicorn

# Create systemd service
sudo nano /etc/systemd/system/coachconnect-backend.service
```

**Service File**:
```ini
[Unit]
Description=CoachConnect Backend
After=network.target

[Service]
User=ubuntu
Group=www-data
WorkingDirectory=/path/to/CoachConnect-CLEAN/backend
Environment="PATH=/path/to/CoachConnect-CLEAN/backend/venv/bin"
ExecStart=/path/to/CoachConnect-CLEAN/backend/venv/bin/gunicorn \
    --workers 4 \
    --bind 127.0.0.1:5000 \
    --timeout 120 \
    app:app

[Install]
WantedBy=multi-user.target
```

**Start Service**:
```bash
sudo systemctl daemon-reload
sudo systemctl enable coachconnect-backend
sudo systemctl start coachconnect-backend
sudo systemctl status coachconnect-backend
```

### 5. Setup Celery Workers

```bash
# Create celery service
sudo nano /etc/systemd/system/coachconnect-celery.service
```

**Service File**:
```ini
[Unit]
Description=CoachConnect Celery Worker
After=network.target

[Service]
User=ubuntu
Group=www-data
WorkingDirectory=/path/to/CoachConnect-CLEAN/backend
Environment="PATH=/path/to/CoachConnect-CLEAN/backend/venv/bin"
ExecStart=/path/to/CoachConnect-CLEAN/backend/venv/bin/celery \
    -A app.celery worker \
    --loglevel=info

[Install]
WantedBy=multi-user.target
```

**Start Service**:
```bash
sudo systemctl daemon-reload
sudo systemctl enable coachconnect-celery
sudo systemctl start coachconnect-celery
```

### 6. Setup Frontend

```bash
cd frontend

# Install dependencies
npm install

# Build for production
npm run build

# Files will be in build/ directory
```

### 7. Setup Nginx

```bash
sudo nano /etc/nginx/sites-available/coachconnect
```

**Nginx Configuration**:
```nginx
# Frontend
server {
    listen 80;
    server_name coachconnect.io www.coachconnect.io;

    root /path/to/CoachConnect-CLEAN/frontend/build;
    index index.html;

    location / {
        try_files $uri /index.html;
    }

    location /static/ {
        expires 1y;
        add_header Cache-Control "public, immutable";
    }
}

# Backend API
server {
    listen 80;
    server_name api.coachconnect.io;

    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    # WebSocket support
    location /socket.io {
        proxy_pass http://127.0.0.1:5000;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
}
```

**Enable Site**:
```bash
sudo ln -s /etc/nginx/sites-available/coachconnect /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl restart nginx
```

---

## Database Optimization

### PostgreSQL Configuration

```bash
sudo nano /etc/postgresql/13/main/postgresql.conf
```

**Recommended Settings**:
```ini
# Memory
shared_buffers = 2GB                # 25% of system RAM
effective_cache_size = 6GB          # 75% of system RAM
work_mem = 16MB
maintenance_work_mem = 512MB

# Connections
max_connections = 200

# WAL
wal_buffers = 16MB
checkpoint_completion_target = 0.9

# Query Planner
random_page_cost = 1.1              # For SSD
effective_io_concurrency = 200      # For SSD
```

### Database Backups

**Automated Backup Script**:
```bash
#!/bin/bash
# /usr/local/bin/backup-coachconnect.sh

BACKUP_DIR="/backups/coachconnect"
DATE=$(date +%Y%m%d_%H%M%S)
DB_NAME="coachconnect"

# Create backup
pg_dump $DB_NAME | gzip > $BACKUP_DIR/coachconnect_$DATE.sql.gz

# Delete backups older than 30 days
find $BACKUP_DIR -name "coachconnect_*.sql.gz" -mtime +30 -delete

# Upload to S3 (optional)
aws s3 cp $BACKUP_DIR/coachconnect_$DATE.sql.gz s3://backups/coachconnect/
```

**Add to Cron**:
```bash
sudo crontab -e
0 2 * * * /usr/local/bin/backup-coachconnect.sh
```

---

## Monitoring & Logging

### Setup Sentry (Error Tracking)

```bash
# Add to backend/.env
SENTRY_DSN=https://...@sentry.io/...

# Already integrated in application
```

### Setup Log Rotation

```bash
sudo nano /etc/logrotate.d/coachconnect
```

**Configuration**:
```
/var/log/coachconnect/*.log {
    daily
    rotate 30
    compress
    delaycompress
    notifempty
    create 0640 ubuntu www-data
    sharedscripts
    postrotate
        systemctl reload coachconnect-backend > /dev/null 2>&1 || true
    endscript
}
```

### Health Check Endpoints

**Backend Health Check**:
```
GET https://api.coachconnect.io/health
```

**Monitor Script**:
```bash
#!/bin/bash
# /usr/local/bin/health-check.sh

response=$(curl -s -o /dev/null -w "%{http_code}" https://api.coachconnect.io/health)

if [ $response -ne 200 ]; then
    echo "API is down! Status: $response"
    # Send alert (email, Slack, PagerDuty, etc.)
fi
```

---

## Performance Tuning

### Enable Caching

**Redis Configuration**:
```bash
sudo nano /etc/redis/redis.conf
```

```ini
# Memory
maxmemory 2gb
maxmemory-policy allkeys-lru

# Persistence
save 900 1
save 300 10
save 60 10000
```

### Enable Compression

**Nginx Gzip**:
```nginx
gzip on;
gzip_vary on;
gzip_min_length 1024;
gzip_types text/plain text/css text/xml text/javascript 
           application/x-javascript application/xml+rss 
           application/json application/javascript;
```

---

## Security Hardening

### Firewall Setup

```bash
# Install UFW
sudo apt-get install ufw

# Default policies
sudo ufw default deny incoming
sudo ufw default allow outgoing

# Allow SSH
sudo ufw allow 22/tcp

# Allow HTTP/HTTPS
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp

# Enable firewall
sudo ufw enable
```

### Fail2Ban (Brute Force Protection)

```bash
# Install Fail2Ban
sudo apt-get install fail2ban

# Configure
sudo cp /etc/fail2ban/jail.conf /etc/fail2ban/jail.local
sudo nano /etc/fail2ban/jail.local
```

### SSL/TLS Hardening

**Nginx SSL Configuration**:
```nginx
ssl_protocols TLSv1.2 TLSv1.3;
ssl_ciphers 'ECDHE-ECDSA-AES128-GCM-SHA256:ECDHE-RSA-AES128-GCM-SHA256';
ssl_prefer_server_ciphers on;
ssl_session_cache shared:SSL:10m;
ssl_session_timeout 10m;
add_header Strict-Transport-Security "max-age=31536000; includeSubDomains" always;
```

---

## Scaling Considerations

### Load Balancing

**Multiple Backend Servers**:
```nginx
upstream backend {
    server backend1.internal:5000;
    server backend2.internal:5000;
    server backend3.internal:5000;
}

server {
    location / {
        proxy_pass http://backend;
    }
}
```

### Database Replication

**Master-Slave Setup**:
- Master: Write operations
- Slaves: Read operations
- Use pgpool for connection pooling and load balancing

---

## Troubleshooting

### Common Issues

**Issue**: Database connection errors
**Solution**: Check PostgreSQL service, connection limits, credentials

**Issue**: High memory usage
**Solution**: Increase worker memory, optimize queries, add caching

**Issue**: Slow API responses
**Solution**: Add database indexes, enable Redis caching, optimize queries

---

## Post-Deployment Checklist

- [ ] SSL certificates configured and auto-renewal enabled
- [ ] Database backups scheduled and tested
- [ ] Monitoring and error tracking configured
- [ ] Log rotation configured
- [ ] Firewall rules applied
- [ ] Security hardening completed
- [ ] Health checks running
- [ ] Performance optimization applied
- [ ] Admin user created
- [ ] Test all critical features
- [ ] Load testing completed

---

## Support

For deployment assistance:
- Email: devops@coachconnect.io
- Documentation: https://docs.coachconnect.io
- Status Page: https://status.coachconnect.io

---

**Successfully deployed? You're ready to change the coaching world!** 🚀
