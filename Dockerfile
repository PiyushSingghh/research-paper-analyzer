FROM python:3.12-slim

WORKDIR /app
ENV HF_HOME=/app/models

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY src src
COPY data/index data/index
COPY data/raw/metadata data/raw/metadata

# Download the models while building, so the first question is not slow.
RUN python -c "from src.retrieve import EMBEDDER, load_embedder, load_reranker; load_embedder(EMBEDDER); load_reranker()" \
    && useradd app
USER app

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
