FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf

WORKDIR /app

# torch CPU primeiro: evita baixar ~2 GB de bibliotecas CUDA.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements.txt .
RUN pip install -r requirements.txt

# Baixa o modelo na build: o container sobe sem depender do Hugging Face.
ARG EMBEDDING_MODEL_NAME=intfloat/multilingual-e5-small
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL_NAME}')"

COPY app ./app
COPY migrations ./migrations
COPY eval ./eval

RUN useradd --create-home --uid 10001 appuser && chown -R appuser /app /opt/hf
USER appuser

EXPOSE 8083
# --http h11: o RestClient do Java (JDK HttpClient) manda "Upgrade: h2c"; o parser
# httptools descarta o corpo nesses pedidos (400 "body: Field required"). O h11 ignora o upgrade.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8083", "--http", "h11"]
