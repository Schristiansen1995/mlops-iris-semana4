# Imagen de la API de inferencia (FastAPI + cliente de MLflow).
# Versión de Python probada con requirements.txt: 3.13.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Primero las dependencias: Docker reutiliza esta capa si solo cambia app.py.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app.py .

EXPOSE 8000

# La API responde con JSON en /health; si no responde, el contenedor figura como unhealthy.
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

# --no-access-log: las peticiones ya se registran en JSON desde app.py.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
