FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY webapp/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir --timeout 120 --retries 10 -r requirements.txt

COPY webapp/ ./webapp/
COPY artifacts/ ./artifacts/

RUN useradd --create-home --uid 10001 appuser

USER appuser

EXPOSE 8000

CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--worker-class", "gthread", "--threads", "4", "--access-logfile", "-", "webapp.app:app"]
