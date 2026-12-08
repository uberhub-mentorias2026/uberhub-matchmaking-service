# UberHub Matchmaking Service (`v0.5.0`)

Recomendação de mentores com **busca híbrida** (vetorial `multilingual-e5-small` + full-text em português, fundidas por Reciprocal Rank Fusion), **scoring multi-critério auditável** e revalidação dos candidatos antes do ranking final.

## Subir com Docker

```bash
docker compose up --build        # banco em 5433, API em http://localhost:8083
curl localhost:8083/health
```

A primeira build baixa o torch CPU e o modelo (~470 MB); depois o container sobe sem rede.

## Rodar localmente

```bash
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch   # opcional: evita CUDA
pip install -r requirements-dev.txt
docker compose up -d db
uvicorn app.main:app --port 8083 --reload
```

## Testes

```bash
pytest                               # unitários; testes com banco usam testcontainers (Docker)
TEST_DATABASE_URL=postgresql://matchmaker:password@localhost:5433/postgres pytest   # usa um banco seu
pytest -m e5                         # teste semântico com o modelo real
```

## Avaliação

```bash
python -m eval.run_eval --reset --sweep-threshold --out eval/results.json
```

`--reset` limpa `mentors_index` e `processed_events` do banco em `EVAL_DATABASE_URL` (ou `DATABASE_URL`).

## Configuração

| Variável | Padrão | Uso |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql://matchmaker:password@localhost:5433/matchmaking` | Banco |
| `EMBEDDING_PROVIDER` | `e5` | `e5` (produção) ou `hashing` (dublê de teste) |
| `EMBEDDING_MODEL_NAME` | `intfloat/multilingual-e5-small` | Modelo (precisa ter 384 dimensões) |
| `EMBEDDING_COSINE_FLOOR` | `0.70` | Cosseno típico de textos sem relação no e5 |
| `MATCH_WEIGHT_<CAMPO>` | ver `ScoreWeights` | Sobrescreve um peso |
| `OPERATIONAL_FIT_THRESHOLD` | `0.25` | Limiar da atenuação operacional |
| `OPERATIONAL_ATTENUATION` | `0.35` | Fator aplicado abaixo do limiar |

Documentação: [`docs/ADRs.md`](docs/ADRs.md) e [`docs/one-pager.md`](docs/one-pager.md).
