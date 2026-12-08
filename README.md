# UberHub Matchmaking Service (`v0.6.0`)

Escolhe o mentor mais compatível entre os mentores aprovados que o **Mentorship** envia. Ranking híbrido (embeddings `multilingual-e5-small` + sinais lexicais), score auditável e JWT HS256.

## Contrato

```http
POST /api/v1/matchmaking
Authorization: Bearer <JWT HS256>
Content-Type: application/json

{
  "menteeId": "mentee-42",
  "preferences": { "expertise": ["Java", "Microsserviços"], "availableTimes": [],
                   "preferredLanguage": null, "sessionFormat": "online" },
  "availableMentors": [
    { "mentorId": "mentor-demo-1", "miniBio": "Backend Java e carreira.",
      "areas": ["Java", "Spring Boot"], "schedulingLink": "https://...", "status": "APPROVED" }
  ]
}
```

```json
{ "mentorId": "mentor-demo-1", "matchScore": 0.82, "confidence": "high" }
```

Erros: `{status, error, message, path, timestamp}`. 400 `validation_error`, 401 `unauthorized`, 403 `forbidden`, 404 `no_eligible_mentor`, 503 `matchmaking_unavailable`. O cabeçalho `X-Match-Request-Id` identifica o pedido na auditoria. OpenAPI completo em [`docs/openapi.json`](docs/openapi.json) e em `/docs` com o serviço no ar.

No Mentorship: `MATCHMAKING_URL=http://localhost:8083`, `MATCHMAKING_STUB=false` e o mesmo `JWT_SECRET`.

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
uvicorn app.main:app --port 8083 --http h11 --reload
```

## Testes

```bash
pytest                               # testes com banco usam testcontainers (Docker)
TEST_DATABASE_URL=postgresql://matchmaker:password@localhost:5433/postgres pytest   # usa um banco seu
pytest -m e5                         # teste semântico com o modelo real
```

## Avaliação

```bash
python -m eval.run_eval -v --out eval/results.json      # não precisa de banco
```

## Configuração

| Variável | Padrão | Uso |
| --- | --- | --- |
| `DATABASE_URL` | `postgresql://matchmaker:password@localhost:5433/matchmaking` | Cache de vetores e auditoria |
| `JWT_SECRET` | segredo de dev do Mentorship | Segredo HS256 compartilhado (defina em produção) |
| `JWT_ROLES_CLAIM` | `roles,role` | Claim com as roles (usa o primeiro presente) |
| `MATCHMAKING_ROLES` | vazio (qualquer token válido) | Roles aceitas no `POST /api/v1/matchmaking` |
| `AUDIT_ROLES` | `ROLE_ADMIN,ROLE_SERVICE` | Roles aceitas nos endpoints de auditoria |
| `ACCEPTED_MENTOR_STATUSES` | `APPROVED` | Status do Profile considerados elegíveis |
| `EMBEDDING_PROVIDER` | `e5` | `e5` (produção) ou `hashing` (dublê de teste) |
| `EMBEDDING_MODEL_NAME` | `intfloat/multilingual-e5-small` | Modelo (precisa ter 384 dimensões) |
| `EMBEDDING_COSINE_FLOOR` | `0.80` | Piso do cosseno no e5-small (calibrado com `eval.run_eval --sweep-floor`) |
| `EMBEDDING_WARMUP` | `true` | Carrega o modelo na subida |
| `MATCH_WEIGHT_<CAMPO>` | ver `ScoreWeights` | Sobrescreve um peso |
| `MATCH_CONFIDENCE_HIGH` / `_MEDIUM` | `0.60` / `0.35` | Limiares de `confidence` |
| `MATCH_MIN_SCORE` | `0` | Abaixo disso responde 404 em vez de um mentor fraco |
| `AUDIT_TOP_N` | `3` | Colocados gravados em `match_decisions` |

Documentação: [`docs/ADRs.md`](docs/ADRs.md) e [`docs/one-pager.md`](docs/one-pager.md).
