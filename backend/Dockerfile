FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# CPU-only PyTorch keeps the image far smaller than the default CUDA build.
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN useradd --create-home appuser && mkdir -p /app/storage /home/appuser/.cache && chown -R appuser /app /home/appuser
USER appuser
EXPOSE 8000
# Migrations run on every start (idempotent), then the API. --proxy-headers makes request.client the real
# customer address from nginx's X-Forwarded-For (otherwise every customer shares nginx's IP and one rate-limit
# bucket). '*' is safe here only because compose publishes port 8000 on 127.0.0.1: nothing but nginx can reach it.
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips='*'"]
