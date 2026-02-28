
# Dockerfile for GPT-OSS API or UI
FROM python:3.10-slim AS base

WORKDIR /app

# Install dependencies first (better layer caching)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code only
COPY api_gptoss.py streamlit_gptoss.py run_app.sh /app/

# Create non-root user
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Default to inference API
CMD ["uvicorn", "api_gptoss:app", "--host", "0.0.0.0", "--port", "8000"]
