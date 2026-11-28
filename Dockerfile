FROM python:3.11-slim
WORKDIR /srv
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY climaandes climaandes
COPY app app
COPY models models
# data/static.npz se monta como volumen (ver docker-compose.yml)
ENV QASA_SOURCE=gfs QASA_SCHEDULER=1 QASA_TTL_HOURS=3
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
