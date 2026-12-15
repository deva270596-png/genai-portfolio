FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rag_qa ./rag_qa
COPY agent ./agent
COPY service ./service
COPY data ./data

# Run as a non-root user
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# ANTHROPIC_API_KEY is passed in at run time; never bake it into the image.
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000"]
