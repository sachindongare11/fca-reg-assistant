FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models
WORKDIR /app

# CPU-only torch keeps the image small (the default wheel bundles CUDA).
RUN pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY src ./src
# Editable install: the package locates prompts/ and data/ relative to /app.
RUN pip install -e .

COPY prompts ./prompts
COPY data/synthetic ./data/synthetic
COPY eval/dev_retrieval.jsonl eval/questions.jsonl ./eval/

EXPOSE 8000 8501
CMD ["python", "-m", "fca_rag.api.bootstrap"]
