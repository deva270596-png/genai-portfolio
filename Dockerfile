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

# Hosting platforms such as Render set PORT; locally it defaults to 8000.
ENV PORT=8000
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:' + os.environ['PORT'] + '/health')" || exit 1

# ANTHROPIC_API_KEY is passed in at run time; never bake it into the image.
CMD ["sh", "-c", "uvicorn service.main:app --host 0.0.0.0 --port ${PORT}"]
