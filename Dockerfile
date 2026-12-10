FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATABASE_PATH=/app/data/wardguard.db

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# On-device wake-word engine for hands-free mode (~47 MB, checksum-pinned). Its own layer, so code
# changes don't re-download it. If the download fails the build still succeeds; hands-free is then
# reported as unavailable and the rest of the app works as before.
COPY scripts/fetch_wakeword.py ./scripts/
RUN python scripts/fetch_wakeword.py

COPY app ./app
COPY scripts ./scripts
COPY tests ./tests
COPY .env.example ./
RUN mkdir -p /app/data

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/config/status')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
