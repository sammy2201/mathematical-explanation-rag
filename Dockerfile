FROM python:3.13.5-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY RAG/requirements.txt /app/RAG/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/RAG/requirements.txt

COPY . /app

CMD ["python", "RAG/experiment/multimodal_rag.py", "--help"]
