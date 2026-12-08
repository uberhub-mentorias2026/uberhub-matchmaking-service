# Correções do UberHub Matchmaking Service (v0.4.0 → v0.5.0)

Este documento traz o código das correções da *Requisição de correção* que continuam válidas depois da mudança de contrato para `POST /api/v1/matchmaking`. Cada bloco diz qual arquivo cria, substitui ou altera e o que faz. No fim há a revisão e o roteiro de testes.

Tudo foi escrito a partir do zip e testado aqui num Postgres 16 com pgvector: **22 testes passaram e 2 foram pulados** (os do modelo e5, porque o Hugging Face não é acessível deste ambiente). Junto com este documento vão `matchmaking-v0.5.0-arquivos.zip` (os arquivos já prontos, na mesma estrutura do repositório) e `matchmaking-v0.5.0.patch` (para aplicar com `git am`).

## Escopo

| CR | Situação | Onde |
| --- | --- | --- |
| CR-01 Embeddings semânticos | Feito | `app/embeddings.py`, `app/indexer.py`, `app/reindex.py`, migration 003 |
| CR-02 Avaliação reproduzível | Feito (falta rodar com o e5) | `eval/run_eval.py`, `eval/dataset.json` |
| CR-04 LIMIT sem ORDER BY | Feito | `app/matcher.py` |
| CR-05 goal_alignment | Feito (renomeado para `availability_fit`) | `app/schemas.py`, `app/scoring.py` |
| CR-06 Pesos duplicados | Feito | `app/config.py`, `app/schemas.py`, migration 003 |
| CR-07 Atenuação relativa | Feito (falta calibrar com o e5) | `app/scoring.py`, `eval/run_eval.py --sweep-threshold` |
| CR-08 Idempotência | Só no indexer (o lado do `/match-requests` muda com o novo endpoint) | `app/indexer.py` |
| CR-11 Auditoria dos descartados | Feito | `app/matcher.py`, `app/main.py`, migration 003 |
| CR-14 Empacotamento | Feito | `Dockerfile`, `docker-compose.yml`, `.gitignore`, `requirements*.txt` |
| CR-15 Health e versão | Feito | `app/main.py`, `app/config.py` |
| CR-16 Testes | Feito, menos o teste do circuit breaker | `tests/` |
| CR-17 Documentação | Feito para ADR-002, ADR-004, ADR-005, one-pager e README | `docs/`, `README.md` |
| CR-03, CR-09, CR-10, CR-12, CR-13 | Deixados para a etapa do endpoint | A análise integrada muda ou torna obsoletos |

---

## 1. CR-01: embeddings reais

### `app/embeddings.py` (substitui o arquivo inteiro)

Cria a interface `EmbeddingProvider` com `embed_query` e `embed_passage`. A implementação de produção é o `multilingual-e5-small` (384 dimensões, prefixos `query:` e `passage:`, vetor normalizado). O modelo só carrega no primeiro uso, então os testes não dependem do torch. O hashing antigo virou `HashingEmbeddingProvider`, só para testes. `text_hash` e `mentor_passage_text` dão o hash que decide se o vetor precisa ser recalculado. `cosine_floor` (0,70 no e5) informa o cosseno típico entre textos sem relação e é usado pelo CR-07.

```python
"""Provedores de embedding (CR-01).

Produção usa um modelo multilíngue real (intfloat/multilingual-e5-small, 384 dim).
O provedor por hashing de n-gramas fica apenas como dublê de teste: é determinístico,
não baixa nada, mas NÃO é semântico.
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
from functools import lru_cache
from typing import Protocol, runtime_checkable

import numpy as np

EMBEDDING_DIM = 384


@runtime_checkable
class EmbeddingProvider(Protocol):
    model_name: str
    dim: int
    # Cosseno típico entre textos sem relação. Usado para reescalar a similaridade
    # para [0, 1] em termos absolutos (ver scoring.rescale_cosine / CR-07).
    cosine_floor: float

    def embed_query(self, text: str) -> list[float]: ...

    def embed_passage(self, text: str) -> list[float]: ...


class E5EmbeddingProvider:
    """multilingual-e5: exige os prefixos 'query: ' e 'passage: '."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        device: str | None = None,
        cosine_floor: float = 0.70,
    ) -> None:
        self.model_name = model_name
        self.dim = EMBEDDING_DIM
        self.cosine_floor = cosine_floor
        self._device = device
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    # Import tardio: os testes com o dublê não precisam de torch.
                    from sentence_transformers import SentenceTransformer

                    model = SentenceTransformer(self.model_name, device=self._device)
                    dim = model.get_sentence_embedding_dimension()
                    if dim != self.dim:
                        raise RuntimeError(
                            f"Modelo {self.model_name} tem {dim} dimensões; "
                            f"a coluna embedding é vector({self.dim})."
                        )
                    self._model = model
        return self._model

    def _encode(self, text: str) -> list[float]:
        vec = self._load().encode(text, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._encode(f"query: {text}")

    def embed_passage(self, text: str) -> list[float]:
        return self._encode(f"passage: {text}")


class HashingEmbeddingProvider:
    """Dublê de teste: hashing de n-gramas de caracteres (o antigo generate_embedding)."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.model_name = "test-hashing-ngrams"
        self.dim = dim
        self.cosine_floor = 0.0

    @staticmethod
    def _features(text: str) -> list[str]:
        clean = re.sub(r"[^a-z0-9áàâãéèêíïóôõöúçñ\s-]", " ", text.lower())
        tokens = [t for t in clean.split() if len(t) >= 2]
        features = list(tokens)
        for token in tokens:
            padded = f"<{token}>"
            for n in (3, 4, 5):
                if len(padded) >= n:
                    features.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
        return features

    def _encode(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat in self._features(text):
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            vec[h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
        norm = np.linalg.norm(vec)
        return (vec / norm).tolist() if norm > 0 else vec.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)

    def embed_passage(self, text: str) -> list[float]:
        return self._encode(text)


@lru_cache(maxsize=1)
def get_embedding_provider() -> EmbeddingProvider:
    """Escolhe o provedor por EMBEDDING_PROVIDER (e5 | hashing). Padrão: e5."""
    kind = os.getenv("EMBEDDING_PROVIDER", "e5").lower()
    if kind == "hashing":
        return HashingEmbeddingProvider()
    if kind == "e5":
        floor_env = os.getenv("EMBEDDING_COSINE_FLOOR")
        return E5EmbeddingProvider(
            model_name=os.getenv("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-small"),
            device=os.getenv("EMBEDDING_DEVICE") or None,
            cosine_floor=float(floor_env) if floor_env else 0.70,
        )
    raise ValueError(f"EMBEDDING_PROVIDER desconhecido: {kind!r}")


def mentor_passage_text(bio: str, skills: list[str]) -> str:
    """Texto do mentor que vira vetor. Mudou o texto, muda o hash, recalcula o vetor."""
    return f"{bio.strip()} {' '.join(s.strip() for s in skills)}".strip()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a), np.asarray(b)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb)) or 1.0
    return float(va @ vb) / denom
```

### `migrations/003_corrections.sql` (novo)

Adiciona `embedding_model` e `text_hash` ao índice e marca os vetores antigos como `legacy-hashing`. Também adiciona `weights` em `match_decisions` (CR-06), renomeia `goal_alignment` nas decisões já gravadas (CR-05) e cria `match_discards` (CR-11).

```sql
-- 003: correções CR-01, CR-05, CR-06 e CR-11.

-- CR-01: rastrear qual modelo gerou o vetor e o hash do texto embutido.
ALTER TABLE mentors_index
    ADD COLUMN IF NOT EXISTS embedding_model VARCHAR(128),
    ADD COLUMN IF NOT EXISTS text_hash CHAR(64);

-- Vetores antigos vieram do hashing (sem modelo): ficam marcados para reindexação
-- (python -m app.reindex recalcula todos cujo embedding_model difere do atual).
UPDATE mentors_index SET embedding_model = 'legacy-hashing' WHERE embedding_model IS NULL;

-- CR-06: pesos usados em cada decisão.
ALTER TABLE match_decisions ADD COLUMN IF NOT EXISTS weights JSONB;

-- CR-05: renomeia a chave goal_alignment -> availability_fit nas decisões antigas.
UPDATE match_decisions
SET score_breakdown = (score_breakdown - 'goal_alignment')
    || jsonb_build_object('availability_fit', score_breakdown -> 'goal_alignment')
WHERE score_breakdown ? 'goal_alignment';

-- CR-11: candidatos descartados na revalidação, com o motivo.
CREATE TABLE IF NOT EXISTS match_discards (
    id UUID PRIMARY KEY,
    match_request_id UUID NOT NULL REFERENCES match_requests(id) ON DELETE CASCADE,
    mentor_id VARCHAR(64) NOT NULL,
    reason VARCHAR(32) NOT NULL
        CHECK (reason IN ('inactive', 'no_slots', 'missing_in_origin')),
    is_active BOOLEAN,
    available_slots INT,
    revalidation_status VARCHAR(32) NOT NULL,
    algorithm_version VARCHAR(32) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_discards_mentor
    ON match_discards (mentor_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_discards_request
    ON match_discards (match_request_id);
```

### `app/indexer.py` (substitui o arquivo inteiro)

A ordem agora segue o que o CR pede: primeiro reserva o `event_id` com `INSERT ... ON CONFLICT DO NOTHING` (resolve a corrida do CR-08 no indexer), depois trava a linha do mentor e descarta evento antigo, e só então decide o vetor. O modelo só roda se o hash do texto ou o modelo mudaram. Se só a carga ou o horário mudou, o vetor atual é mantido.

```python
"""Indexador idempotente e versionado de eventos de mentor (CR-01, CR-08 no indexer).

Ordem do fluxo, numa única transação:
  1. Reserva o event_id (INSERT ... ON CONFLICT DO NOTHING). Duplicado sai aqui.
  2. Trava a linha do mentor e compara versões. Evento antigo sai aqui.
  3. Só então decide o vetor: recalcula apenas se o texto (hash) ou o modelo mudou.
  4. Upsert monotônico e grava o status final do evento.
"""
import psycopg
from pgvector.psycopg import register_vector

from app.config import DATABASE_URL
from app.embeddings import (
    EmbeddingProvider,
    get_embedding_provider,
    mentor_passage_text,
    text_hash,
)
from app.schemas import EventIngestionResult, MentorProfileEvent

UPSERT_SQL = """
    INSERT INTO mentors_index (
        mentor_id, name, bio, skills, language, format,
        experience_years, current_load, max_load,
        availability_slots, is_active, embedding, embedding_model, text_hash,
        search_tsv, version, updated_at
    )
    VALUES (
        %(mentor_id)s, %(name)s, %(bio)s, %(skills)s, %(language)s, %(format)s,
        %(experience_years)s, %(current_load)s, %(max_load)s,
        %(availability_slots)s, %(is_active)s, %(embedding)s, %(embedding_model)s, %(text_hash)s,
        setweight(to_tsvector('portuguese', %(fts_skills)s), 'A') ||
        setweight(to_tsvector('portuguese', %(fts_name)s), 'B') ||
        setweight(to_tsvector('portuguese', %(fts_bio)s), 'C'),
        %(version)s,
        NOW()
    )
    ON CONFLICT (mentor_id) DO UPDATE SET
        name = EXCLUDED.name,
        bio = EXCLUDED.bio,
        skills = EXCLUDED.skills,
        language = EXCLUDED.language,
        format = EXCLUDED.format,
        experience_years = EXCLUDED.experience_years,
        current_load = EXCLUDED.current_load,
        max_load = EXCLUDED.max_load,
        availability_slots = EXCLUDED.availability_slots,
        is_active = EXCLUDED.is_active,
        -- NULL = texto não mudou: mantém o vetor atual sem chamar o modelo.
        embedding = COALESCE(EXCLUDED.embedding, mentors_index.embedding),
        embedding_model = EXCLUDED.embedding_model,
        text_hash = EXCLUDED.text_hash,
        search_tsv = EXCLUDED.search_tsv,
        version = EXCLUDED.version,
        updated_at = NOW()
    WHERE EXCLUDED.version > mentors_index.version;
"""


def _result(event: MentorProfileEvent, status: str, recomputed: bool = False) -> EventIngestionResult:
    return EventIngestionResult(
        event_id=event.event_id,
        mentor_id=event.mentor_id,
        version=event.version,
        status=status,
        embedding_recomputed=recomputed,
    )


def upsert_mentor_event(
    event: MentorProfileEvent,
    provider: EmbeddingProvider | None = None,
    database_url: str | None = None,
) -> EventIngestionResult:
    provider = provider or get_embedding_provider()
    passage = mentor_passage_text(event.bio, event.skills)
    new_hash = text_hash(passage)

    with psycopg.connect(database_url or DATABASE_URL) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            # 1. Idempotência sem corrida: o UNIQUE decide, não um SELECT anterior.
            cur.execute(
                """
                INSERT INTO processed_events (event_id, mentor_id, event_version, status)
                VALUES (%s, %s, %s, 'processing')
                ON CONFLICT (event_id) DO NOTHING;
                """,
                (event.event_id, event.mentor_id, event.version),
            )
            if cur.rowcount == 0:
                conn.rollback()
                return _result(event, "duplicate_ignored")

            # 2. Versão: trava a linha para que dois eventos do mesmo mentor não se cruzem.
            cur.execute(
                """
                SELECT version, text_hash, embedding_model, embedding IS NOT NULL
                FROM mentors_index WHERE mentor_id = %s FOR UPDATE;
                """,
                (event.mentor_id,),
            )
            current = cur.fetchone()

            if current and current[0] >= event.version:
                status = "stale_version_ignored"
                recomputed = False
            else:
                # 3. Só recalcula o vetor se texto ou modelo mudaram.
                same_text = (
                    current is not None
                    and current[1] == new_hash
                    and current[2] == provider.model_name
                    and current[3]
                )
                embedding = None if same_text else provider.embed_passage(passage)
                recomputed = embedding is not None

                # 4. Upsert monotônico (a cláusula WHERE é a segunda linha de defesa).
                cur.execute(
                    UPSERT_SQL,
                    {
                        **event.model_dump(exclude={"event_id"}),
                        "embedding": embedding,
                        "embedding_model": provider.model_name,
                        "text_hash": new_hash,
                        "fts_skills": " ".join(event.skills),
                        "fts_name": event.name,
                        "fts_bio": event.bio,
                    },
                )
                status = "applied" if cur.rowcount > 0 else "stale_version_ignored"

            cur.execute(
                "UPDATE processed_events SET status = %s WHERE event_id = %s;",
                (status, event.event_id),
            )
        conn.commit()

    return _result(event, status, recomputed)
```

### `app/reindex.py` (novo)

Recalcula os vetores de quem tem `embedding_model` diferente do atual. Rode uma vez depois de aplicar a migration 003 num banco que já tem mentores.

```python
"""Recalcula vetores gerados por outro modelo (ex.: após migrar do hashing para o e5).

Uso: python -m app.reindex
Não mexe em version: o conteúdo do mentor não mudou, só o vetor.
"""
import psycopg
from pgvector.psycopg import register_vector

from app.config import DATABASE_URL
from app.embeddings import get_embedding_provider, mentor_passage_text, text_hash


def reindex(database_url: str | None = None) -> int:
    provider = get_embedding_provider()
    updated = 0
    with psycopg.connect(database_url or DATABASE_URL) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT mentor_id, bio, skills FROM mentors_index
                WHERE embedding IS NULL
                   OR embedding_model IS DISTINCT FROM %s
                FOR UPDATE;
                """,
                (provider.model_name,),
            )
            rows = cur.fetchall()
            for mentor_id, bio, skills in rows:
                passage = mentor_passage_text(bio, skills)
                cur.execute(
                    """
                    UPDATE mentors_index
                    SET embedding = %s, embedding_model = %s, text_hash = %s, updated_at = NOW()
                    WHERE mentor_id = %s;
                    """,
                    (provider.embed_passage(passage), provider.model_name, text_hash(passage), mentor_id),
                )
                updated += 1
        conn.commit()
    return updated


if __name__ == "__main__":
    print(f"Mentores reindexados: {reindex()}")
```

---

## 2. CR-04, CR-11 e a base do CR-02: matcher

### `app/matcher.py` (substitui o arquivo inteiro)

- **CR-04:** `vector_ranked` e `lexical_ranked` fazem `ORDER BY` antes do `LIMIT`, com desempate por `mentor_id`. O ranking final também desempata por `mentor_id`, então empates saem sempre na mesma ordem.
- Um candidato que veio só do lado lexical tinha cosseno 0. Agora o cosseno real é calculado.
- O pipeline foi separado em `rank_candidates` (sem gravar nada), usado pela API e pela avaliação, e `_persist_outcome`, que grava decisões, pesos e descartados.
- **CR-11:** cada candidato descartado vai para `match_discards` com o motivo: `inactive`, `no_slots` ou `missing_in_origin`.

```python
import logging
from dataclasses import dataclass, field
from typing import Protocol
from uuid import UUID, uuid4

import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from app.config import (
    ALGORITHM_VERSION,
    CANDIDATE_MARGIN_MULTIPLIER,
    DATABASE_URL,
    RRF_K,
    SCORE_WEIGHTS,
)
from app.embeddings import EmbeddingProvider, get_embedding_provider
from app.origin_client import (
    OriginMentorStatus,
    OriginServiceUnavailableError,
    ResilientOriginClient,
)
from app.schemas import (
    CandidateMatch,
    DiscardedCandidate,
    MatchRequestCreate,
    ScoreWeights,
)
from app.scoring import calculate_candidate_score

logger = logging.getLogger("matchmaking.matcher")


class OriginClient(Protocol):
    def revalidate_batch(self, mentor_ids: list[str]) -> dict[str, OriginMentorStatus]: ...


# CR-04: cada CTE ordena antes do LIMIT, com desempate determinístico por mentor_id.
HYBRID_SEARCH_SQL = """
    WITH filtered_mentors AS (
        SELECT
            mentor_id,
            name,
            skills,
            format,
            experience_years,
            current_load,
            max_load,
            availability_slots,
            embedding,
            search_tsv
        FROM mentors_index
        WHERE is_active = TRUE
          AND language = %(language)s
          AND (format = %(format)s OR format = 'hibrido')
          AND experience_years >= %(min_experience_years)s
    ),
    vector_ranked AS (
        SELECT
            mentor_id,
            1 - (embedding <=> %(query_vec)s::vector) AS cosine_sim,
            ROW_NUMBER() OVER (
                ORDER BY embedding <=> %(query_vec)s::vector ASC, mentor_id ASC
            ) AS vec_rank
        FROM filtered_mentors
        WHERE embedding IS NOT NULL
        ORDER BY vec_rank
        LIMIT %(candidate_limit)s
    ),
    lexical_ranked AS (
        SELECT
            mentor_id,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('portuguese', %(fts_query)s)) DESC,
                         mentor_id ASC
            ) AS lex_rank
        FROM filtered_mentors
        WHERE search_tsv @@ websearch_to_tsquery('portuguese', %(fts_query)s)
        ORDER BY lex_rank
        LIMIT %(candidate_limit)s
    ),
    rrf_fused AS (
        SELECT
            COALESCE(v.mentor_id, l.mentor_id) AS mentor_id,
            v.cosine_sim AS cosine_sim,
            (
                COALESCE(1.0 / (%(rrf_k)s + v.vec_rank), 0.0) +
                COALESCE(1.0 / (%(rrf_k)s + l.lex_rank), 0.0)
            ) AS rrf_raw
        FROM vector_ranked v
        FULL OUTER JOIN lexical_ranked l ON v.mentor_id = l.mentor_id
    )
    SELECT
        f.mentor_id,
        f.name,
        f.skills,
        f.format,
        f.experience_years,
        f.current_load,
        f.max_load,
        f.availability_slots,
        -- Candidato que só veio do lexical: calcula o cosseno real em vez de assumir 0.
        COALESCE(r.cosine_sim, 1 - (f.embedding <=> %(query_vec)s::vector), 0.0) AS cosine_sim,
        r.rrf_raw
    FROM rrf_fused r
    JOIN filtered_mentors f ON f.mentor_id = r.mentor_id
    ORDER BY r.rrf_raw DESC, f.mentor_id ASC
    LIMIT %(candidate_limit)s;
"""


@dataclass
class RankingOutcome:
    selected: list[CandidateMatch]
    discarded: list[DiscardedCandidate]
    revalidation_status: str
    weights: ScoreWeights
    retrieved_ids: list[str] = field(default_factory=list)


def build_query_text(payload: MatchRequestCreate) -> str:
    return f"{payload.mentee_need_text} {' '.join(payload.tags)}".strip()


def build_fts_query(query_text: str) -> str:
    terms = " OR ".join(t for t in query_text.replace("-", " ").split() if len(t) >= 3)
    return terms or query_text


def _discard_reason(status: OriginMentorStatus | None) -> str | None:
    if status is None:
        return "missing_in_origin"
    if not status.is_active:
        return "inactive"
    if status.available_slots <= 0:
        return "no_slots"
    return None


def rank_candidates(
    conn: psycopg.Connection,
    payload: MatchRequestCreate,
    origin_client: OriginClient,
    *,
    provider: EmbeddingProvider | None = None,
    weights: ScoreWeights | None = None,
    fit_threshold: float | None = None,
    request_id: UUID | None = None,
) -> RankingOutcome:
    """Busca híbrida + revalidação + scoring. Sem efeitos colaterais no banco.

    É o mesmo caminho usado pela API e pelo script de avaliação (CR-02).
    """
    provider = provider or get_embedding_provider()
    weights = weights or SCORE_WEIGHTS
    query_text = build_query_text(payload)

    with conn.cursor() as cur:
        cur.execute(
            HYBRID_SEARCH_SQL,
            {
                "query_vec": provider.embed_query(query_text),
                "fts_query": build_fts_query(query_text),
                "language": payload.filters.language,
                "format": payload.filters.format,
                "min_experience_years": payload.filters.min_experience_years,
                "candidate_limit": payload.limit * CANDIDATE_MARGIN_MULTIPLIER,
                "rrf_k": RRF_K,
            },
        )
        raw_candidates = cur.fetchall()

    candidate_ids = [row[0] for row in raw_candidates]

    revalidation_status = "validated"
    try:
        origin_statuses = origin_client.revalidate_batch(candidate_ids)
    except OriginServiceUnavailableError as exc:
        logger.warning(
            "Origem indisponível para request %s (%s). Aplicando fallback local.",
            request_id,
            exc,
        )
        revalidation_status = "unrevalidated"
        origin_statuses = {
            row[0]: OriginMentorStatus(
                mentor_id=row[0],
                is_active=True,
                available_slots=max(0, row[6] - row[5]),
            )
            for row in raw_candidates
        }

    scored: list[CandidateMatch] = []
    discarded: list[DiscardedCandidate] = []
    for (
        mentor_id,
        name,
        skills,
        mentor_format,
        experience_years,
        _current_load,
        max_load,
        mentor_slots,
        cosine_sim,
        rrf_raw,
    ) in raw_candidates:
        status = origin_statuses.get(mentor_id)
        reason = _discard_reason(status)
        if reason:
            discarded.append(
                DiscardedCandidate(
                    mentor_id=mentor_id,
                    reason=reason,
                    is_active=status.is_active if status else None,
                    available_slots=status.available_slots if status else None,
                )
            )
            continue

        total_score, breakdown = calculate_candidate_score(
            requested_tags=payload.tags,
            mentor_skills=skills,
            cosine_sim=float(cosine_sim),
            rrf_raw=float(rrf_raw),
            experience_years=experience_years,
            min_experience_years=payload.filters.min_experience_years,
            available_slots=status.available_slots,
            max_load=max_load,
            requested_slots=payload.filters.availability_slots,
            mentor_slots=mentor_slots,
            requested_format=payload.filters.format,
            mentor_format=mentor_format,
            weights=weights,
            cosine_floor=provider.cosine_floor,
            rrf_k=RRF_K,
            fit_threshold=fit_threshold,
        )

        explanation = None
        if payload.include_explanation:
            explanation = (
                f"Score {total_score:.2f} | Skills: {breakdown.skills_overlap:.0%}, "
                f"Relevância Híbrida: {breakdown.semantic_similarity:.0%}, "
                f"Vagas ({revalidation_status}): {status.available_slots}/{max_load}."
            )

        scored.append(
            CandidateMatch(
                mentor_id=mentor_id,
                name=name,
                rank=0,
                total_score=total_score,
                score_breakdown=breakdown,
                explanation=explanation,
            )
        )

    # Desempate determinístico: score, depois mentor_id.
    scored.sort(key=lambda c: (-c.total_score, c.mentor_id))
    top_n = scored[: payload.limit]
    for idx, candidate in enumerate(top_n, start=1):
        candidate.rank = idx

    return RankingOutcome(
        selected=top_n,
        discarded=discarded,
        revalidation_status=revalidation_status,
        weights=weights,
        retrieved_ids=candidate_ids,
    )


def _persist_outcome(conn: psycopg.Connection, request_id: UUID, outcome: RankingOutcome) -> None:
    weights_json = Jsonb(outcome.weights.model_dump())
    with conn.cursor() as cur:
        for candidate in outcome.selected:
            cur.execute(
                """
                INSERT INTO match_decisions (
                    id, match_request_id, mentor_id, rank_position,
                    total_score, score_breakdown, algorithm_version, weights
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    uuid4(),
                    request_id,
                    candidate.mentor_id,
                    candidate.rank,
                    candidate.total_score,
                    Jsonb(candidate.score_breakdown.model_dump()),
                    ALGORITHM_VERSION,
                    weights_json,
                ),
            )

        # CR-11: trilha dos descartados, com o motivo.
        for item in outcome.discarded:
            cur.execute(
                """
                INSERT INTO match_discards (
                    id, match_request_id, mentor_id, reason, is_active,
                    available_slots, revalidation_status, algorithm_version
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    uuid4(),
                    request_id,
                    item.mentor_id,
                    item.reason,
                    item.is_active,
                    item.available_slots,
                    outcome.revalidation_status,
                    ALGORITHM_VERSION,
                ),
            )

        cur.execute(
            """
            UPDATE match_requests
            SET status = 'completed',
                revalidation_status = %(revalidation_status)s,
                result = %(result)s,
                algorithm_version = %(algorithm_version)s,
                updated_at = NOW()
            WHERE id = %(id)s;
            """,
            {
                "id": request_id,
                "revalidation_status": outcome.revalidation_status,
                "result": Jsonb([c.model_dump() for c in outcome.selected]),
                "algorithm_version": ALGORITHM_VERSION,
            },
        )


def process_match_request(
    request_id: UUID,
    payload: MatchRequestCreate,
    origin_client: OriginClient | None = None,
) -> None:
    client = origin_client or ResilientOriginClient()
    try:
        with psycopg.connect(DATABASE_URL) as conn:
            register_vector(conn)
            outcome = rank_candidates(conn, payload, client, request_id=request_id)
            _persist_outcome(conn, request_id, outcome)
            conn.commit()
    except Exception:
        logger.exception("Falha ao processar match request %s", request_id)
        with psycopg.connect(DATABASE_URL) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE match_requests SET status = 'failed', updated_at = NOW() WHERE id = %s;",
                    (request_id,),
                )
            conn.commit()
        raise
```

---

## 3. CR-05, CR-06 e CR-07: scoring e configuração

### `app/schemas.py` (substitui o arquivo inteiro)

- `ScoreWeights` passa a ser a única fonte dos pesos padrão (os valores que o código usava de fato: 0,30 / 0,35 / 0,15 / 0,10 / 0,10) e recusa pesos negativos ou soma zero.
- `goal_alignment` virou `availability_fit` em `ScoreWeights` e `ScoreBreakdown`. O alias aceita o nome antigo, então resultados antigos continuam legíveis.
- Novos: `DiscardedCandidate` (CR-11), `weights` em `MentorDecisionAudit` e `embedding_recomputed` em `EventIngestionResult`.

```python
from datetime import datetime
from typing import Literal
from uuid import UUID
from pydantic import AliasChoices, BaseModel, Field, model_validator


class MatchFilters(BaseModel):
    language: str = Field(..., examples=["pt-BR"])
    format: Literal["online", "presencial", "hibrido"] = "online"
    availability_slots: list[str] = Field(default_factory=list)
    min_experience_years: int = Field(default=0, ge=0)


class MatchRequestCreate(BaseModel):
    mentee_need_text: str = Field(..., min_length=10)
    tags: list[str] = Field(default_factory=list)
    filters: MatchFilters
    limit: int = Field(default=3, ge=1, le=10)
    include_explanation: bool = False


class ScoreWeights(BaseModel):
    """Fonte única dos pesos padrão (CR-06). O ambiente sobrescreve via config.load_score_weights."""

    skills_overlap: float = Field(default=0.30, ge=0.0)
    semantic_similarity: float = Field(default=0.35, ge=0.0)
    seniority_fit: float = Field(default=0.15, ge=0.0)
    mentor_load: float = Field(default=0.10, ge=0.0)
    # CR-05: antes "goal_alignment"; mede horário + formato, não objetivos.
    availability_fit: float = Field(
        default=0.10,
        ge=0.0,
        validation_alias=AliasChoices("availability_fit", "goal_alignment"),
    )

    @model_validator(mode="after")
    def _positive_total(self) -> "ScoreWeights":
        if sum(self.model_dump().values()) <= 0:
            raise ValueError("A soma dos pesos precisa ser maior que zero.")
        return self


class ScoreBreakdown(BaseModel):
    skills_overlap: float = Field(..., ge=0.0, le=1.0)
    semantic_similarity: float = Field(..., ge=0.0, le=1.0)
    seniority_fit: float = Field(..., ge=0.0, le=1.0)
    mentor_load: float = Field(..., ge=0.0, le=1.0)
    # Aceita "goal_alignment" para ler decisões antigas gravadas no banco.
    availability_fit: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("availability_fit", "goal_alignment"),
    )


class CandidateMatch(BaseModel):
    mentor_id: str
    name: str
    rank: int
    total_score: float = Field(..., ge=0.0, le=1.0)
    score_breakdown: ScoreBreakdown
    explanation: str | None = None


class MatchRequestAccepted(BaseModel):
    match_request_id: UUID
    status: Literal["processing", "completed", "failed"] = "processing"


class MatchResultResponse(BaseModel):
    match_request_id: UUID
    status: Literal["processing", "completed", "failed"]
    revalidation_status: Literal["validated", "unrevalidated", "pending"]
    algorithm_version: str
    candidates: list[CandidateMatch] = Field(default_factory=list)
    created_at: datetime


class MatchFeedbackCreate(BaseModel):
    mentor_id: str
    decision: Literal["accepted", "rejected"]
    reason: str | None = None


class MentorDecisionAudit(BaseModel):
    decision_id: UUID
    match_request_id: UUID
    mentor_id: str
    rank_position: int
    total_score: float
    score_breakdown: ScoreBreakdown
    algorithm_version: str
    weights: ScoreWeights | None = None  # CR-06: pesos usados nesta decisão
    created_at: datetime


DiscardReason = Literal["inactive", "no_slots", "missing_in_origin"]


class DiscardedCandidate(BaseModel):
    """CR-11: candidato recuperado pela busca e descartado na revalidação."""

    mentor_id: str
    reason: DiscardReason
    is_active: bool | None = None
    available_slots: int | None = None


class MentorProfileEvent(BaseModel):
    event_id: str = Field(..., min_length=3)
    version: int = Field(..., ge=1)
    mentor_id: str
    name: str
    bio: str
    skills: list[str] = Field(default_factory=list)
    language: str = "pt-BR"
    format: Literal["online", "presencial", "hibrido"] = "online"
    experience_years: int = Field(default=0, ge=0)
    current_load: int = Field(default=0, ge=0)
    max_load: int = Field(default=3, ge=1)
    availability_slots: list[str] = Field(default_factory=list)
    is_active: bool = True


class EventIngestionResult(BaseModel):
    event_id: str
    mentor_id: str
    version: int
    status: Literal["applied", "duplicate_ignored", "stale_version_ignored"]
    embedding_recomputed: bool = False
```

### `app/config.py` (substitui o arquivo inteiro)

Uma só versão (`SERVICE_VERSION = "0.5.0"`), da qual derivam a versão do FastAPI e o `algorithm_version` (CR-15). Os pesos vêm de `ScoreWeights` e cada um pode ser sobrescrito por `MATCH_WEIGHT_<CAMPO>` (CR-06). O limiar e o fator da atenuação também vêm do ambiente (CR-07).

```python
"""Configuração única do serviço (CR-06, CR-07, CR-15).

Toda constante ajustável vem de variável de ambiente, com padrão aqui.
"""
import os

from app.schemas import ScoreWeights

# CR-15: uma só versão. FastAPI, README e algorithm_version derivam daqui.
SERVICE_VERSION = "0.5.0"
ALGORITHM_VERSION = f"v{SERVICE_VERSION}-e5-hybrid-rrf"

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://matchmaker:password@localhost:5433/matchmaking",
)

CANDIDATE_MARGIN_MULTIPLIER = int(os.getenv("CANDIDATE_MARGIN_MULTIPLIER", "4"))
RRF_K = int(os.getenv("RRF_K", "60"))

# CR-07: limiar da atenuação operacional. Medido sobre sinais absolutos
# (skills_overlap e cosseno reescalado), não sobre a posição no ranking.
# Calibre com: python -m eval.run_eval --sweep-threshold
OPERATIONAL_FIT_THRESHOLD = float(os.getenv("OPERATIONAL_FIT_THRESHOLD", "0.25"))
OPERATIONAL_ATTENUATION = float(os.getenv("OPERATIONAL_ATTENUATION", "0.35"))

ORIGIN_TIMEOUT_SECONDS = float(os.getenv("ORIGIN_TIMEOUT_SECONDS", "1.5"))
ORIGIN_MAX_RETRIES = int(os.getenv("ORIGIN_MAX_RETRIES", "2"))


def load_score_weights() -> ScoreWeights:
    """CR-06: os padrões ficam só em ScoreWeights; o ambiente sobrescreve campo a campo.

    Ex.: MATCH_WEIGHT_SEMANTIC_SIMILARITY=0.40
    """
    overrides: dict[str, float] = {}
    for field in ScoreWeights.model_fields:
        raw = os.getenv(f"MATCH_WEIGHT_{field.upper()}")
        if raw is not None and raw.strip():
            overrides[field] = float(raw)
    return ScoreWeights(**overrides)


SCORE_WEIGHTS = load_score_weights()
```

### `app/scoring.py` (substitui o arquivo inteiro)

- **CR-05:** `compute_goal_alignment` virou `compute_availability_fit`, com o mesmo cálculo (80% horário, 20% formato).
- **CR-07:** a decisão de atenuar agora usa só sinais absolutos: sobreposição de skills e o cosseno reescalado pelo piso do modelo (`rescale_cosine`). A posição no RRF continua no score, mas não decide mais a atenuação. Sem tags no pedido, conta só a parte semântica, porque `skills_overlap` vale 1,0 por definição e não informa nada.

```python
from app.config import OPERATIONAL_ATTENUATION, OPERATIONAL_FIT_THRESHOLD
from app.schemas import ScoreBreakdown, ScoreWeights


def _normalize_tokens(items: list[str]) -> set[str]:
    return {item.strip().lower() for item in items if item.strip()}


def compute_skills_overlap(requested_tags: list[str], mentor_skills: list[str]) -> float:
    req = _normalize_tokens(requested_tags)
    if not req:
        return 1.0
    skills = _normalize_tokens(mentor_skills)
    return len(req & skills) / len(req)


def rescale_cosine(cosine_sim: float, floor: float = 0.0) -> float:
    """Leva o cosseno para [0, 1] em termos absolutos (CR-07).

    Modelos como o e5 dão ~0.70 até para textos sem relação; o `floor` do provedor
    vira 0 e 1.0 continua 1.0.
    """
    floor = max(0.0, min(0.99, floor))
    return max(0.0, min(1.0, (float(cosine_sim) - floor) / (1.0 - floor)))


def compute_hybrid_relevance(
    cosine_sim: float, rrf_raw: float, rrf_k: int = 60, cosine_floor: float = 0.0
) -> float:
    max_rrf = 2.0 / (rrf_k + 1)
    norm_rrf = max(0.0, min(1.0, float(rrf_raw) / max_rrf))
    return (0.55 * rescale_cosine(cosine_sim, cosine_floor)) + (0.45 * norm_rrf)


def compute_seniority_fit(experience_years: int, min_experience_years: int) -> float:
    if min_experience_years <= 0:
        return min(1.0, experience_years / 10.0)
    if experience_years < min_experience_years:
        return max(0.0, experience_years / min_experience_years)
    bonus = min(1.0, (experience_years - min_experience_years) / 5.0)
    return 0.70 + (0.30 * bonus)


def compute_mentor_load(available_slots: int, max_load: int) -> float:
    capacity = max(1, max_load)
    return max(0.0, min(1.0, available_slots / capacity))


def compute_availability_fit(
    requested_slots: list[str],
    mentor_slots: list[str],
    requested_format: str,
    mentor_format: str,
) -> float:
    """CR-05: antigo goal_alignment. Mede encaixe de horário (80%) e formato (20%)."""
    req = _normalize_tokens(requested_slots)
    if not req:
        slot_score = 1.0
    else:
        avail = _normalize_tokens(mentor_slots)
        slot_score = len(req & avail) / len(req)

    format_score = 1.0 if mentor_format == requested_format else 0.85
    return (0.80 * slot_score) + (0.20 * format_score)


def compute_technical_fit(
    requested_tags: list[str], skills_score: float, cosine_sim: float, cosine_floor: float
) -> float:
    """Aderência técnica em escala absoluta, usada só para decidir a atenuação (CR-07).

    Sem tags no pedido, skills_overlap vale 1.0 por definição e não informa nada;
    nesse caso conta só a similaridade semântica.
    """
    semantic = rescale_cosine(cosine_sim, cosine_floor)
    if not _normalize_tokens(requested_tags):
        return semantic
    return (skills_score + semantic) / 2.0


def calculate_candidate_score(
    *,
    requested_tags: list[str],
    mentor_skills: list[str],
    cosine_sim: float,
    rrf_raw: float,
    experience_years: int,
    min_experience_years: int,
    available_slots: int,
    max_load: int,
    requested_slots: list[str],
    mentor_slots: list[str],
    requested_format: str,
    mentor_format: str,
    weights: ScoreWeights,
    cosine_floor: float = 0.0,
    rrf_k: int = 60,
    fit_threshold: float | None = None,
    attenuation: float | None = None,
) -> tuple[float, ScoreBreakdown]:
    threshold = OPERATIONAL_FIT_THRESHOLD if fit_threshold is None else fit_threshold
    factor = OPERATIONAL_ATTENUATION if attenuation is None else attenuation

    skills_score = compute_skills_overlap(requested_tags, mentor_skills)
    hybrid_score = compute_hybrid_relevance(cosine_sim, rrf_raw, rrf_k, cosine_floor)
    seniority_score = compute_seniority_fit(experience_years, min_experience_years)
    load_score = compute_mentor_load(available_slots, max_load)
    availability_score = compute_availability_fit(
        requested_slots, mentor_slots, requested_format, mentor_format
    )

    breakdown = ScoreBreakdown(
        skills_overlap=round(skills_score, 4),
        semantic_similarity=round(hybrid_score, 4),
        seniority_fit=round(seniority_score, 4),
        mentor_load=round(load_score, 4),
        availability_fit=round(availability_score, 4),
    )

    w = weights
    total_weight = (
        w.skills_overlap + w.semantic_similarity + w.seniority_fit + w.mentor_load + w.availability_fit
    ) or 1.0

    technical_fit = compute_technical_fit(requested_tags, skills_score, cosine_sim, cosine_floor)
    operational_multiplier = 1.0 if technical_fit >= threshold else factor

    weighted_sum = (
        breakdown.skills_overlap * w.skills_overlap
        + breakdown.semantic_similarity * w.semantic_similarity
        + (
            breakdown.seniority_fit * w.seniority_fit
            + breakdown.mentor_load * w.mentor_load
            + breakdown.availability_fit * w.availability_fit
        )
        * operational_multiplier
    ) / total_weight

    return round(max(0.0, min(1.0, weighted_sum)), 4), breakdown
```

---

## 4. CR-11 e CR-15: API

### `app/main.py` (alterações)

`/health` agora executa `SELECT 1` e responde 503 se o banco não responder. A versão vem de `config`. `/decisions/{mentor_id}` devolve os pesos usados e há um endpoint novo, `GET /match-requests/{id}/discards`. O resto do arquivo não mudou.

```diff
@@ -1,15 +1,17 @@
 from contextlib import asynccontextmanager
 from uuid import UUID, uuid4
 from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, status
+from fastapi.responses import JSONResponse
 import psycopg
 from psycopg.types.json import Jsonb
 
-from app.config import ALGORITHM_VERSION, DATABASE_URL
+from app.config import ALGORITHM_VERSION, DATABASE_URL, SERVICE_VERSION
 from app.event_consumer import event_consumer
 from app.indexer import upsert_mentor_event
 from app.matcher import process_match_request
 from app.schemas import (
     CandidateMatch,
+    DiscardedCandidate,
     EventIngestionResult,
     MatchFeedbackCreate,
     MatchRequestAccepted,
@@ -18,6 +20,7 @@ from app.schemas import (
     MentorDecisionAudit,
     MentorProfileEvent,
     ScoreBreakdown,
+    ScoreWeights,
 )
 
 
@@ -28,12 +31,31 @@ async def lifespan(app: FastAPI):
     await event_consumer.stop()
 
 
-app = FastAPI(title="Matchmaking Service", version="0.4.0", lifespan=lifespan)
+app = FastAPI(title="Matchmaking Service", version=SERVICE_VERSION, lifespan=lifespan)
 
 
 @app.get("/health")
-def healthcheck() -> dict[str, str]:
-    return {"status": "ok"}
+def healthcheck():
+    """CR-15: só responde ok se o banco responder."""
+    try:
+        with psycopg.connect(DATABASE_URL, connect_timeout=2) as conn:
+            conn.execute("SELECT 1;")
+    except Exception as exc:  # noqa: BLE001 - qualquer falha de banco derruba o health
+        return JSONResponse(
+            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
+            content={
+                "status": "unavailable",
+                "database": "down",
+                "detail": type(exc).__name__,
+                "version": SERVICE_VERSION,
+            },
+        )
+    return {
+        "status": "ok",
+        "database": "up",
+        "version": SERVICE_VERSION,
+        "algorithm_version": ALGORITHM_VERSION,
+    }
 
 
 @app.post(
@@ -191,7 +213,7 @@ def get_mentor_decisions(mentor_id: str, limit: int = 20) -> list[MentorDecision
             cur.execute(
                 """
                 SELECT id, match_request_id, mentor_id, rank_position,
-                       total_score, score_breakdown, algorithm_version, created_at
+                       total_score, score_breakdown, algorithm_version, created_at, weights
                 FROM match_decisions
                 WHERE mentor_id = %s
                 ORDER BY created_at DESC
@@ -211,6 +233,31 @@ def get_mentor_decisions(mentor_id: str, limit: int = 20) -> list[MentorDecision
             score_breakdown=ScoreBreakdown(**row[5]),
             algorithm_version=row[6],
             created_at=row[7],
+            weights=ScoreWeights(**row[8]) if row[8] else None,
         )
         for row in rows
+    ]
+
+
+@app.get(
+    "/match-requests/{match_request_id}/discards",
+    response_model=list[DiscardedCandidate],
+)
+def get_match_discards(match_request_id: UUID) -> list[DiscardedCandidate]:
+    """CR-11: candidatos descartados na revalidação e o motivo."""
+    with psycopg.connect(DATABASE_URL) as conn:
+        with conn.cursor() as cur:
+            cur.execute(
+                """
+                SELECT mentor_id, reason, is_active, available_slots
+                FROM match_discards
+                WHERE match_request_id = %s
+                ORDER BY created_at, mentor_id;
+                """,
+                (match_request_id,),
+            )
+            rows = cur.fetchall()
+    return [
+        DiscardedCandidate(mentor_id=r[0], reason=r[1], is_active=r[2], available_slots=r[3])
+        for r in rows
     ]
\ No newline at end of file
```

### `app/origin_client.py` (acréscimo no fim do arquivo)

`StaticOriginClient` é a origem falsa usada pela avaliação e pelos testes. Ela substitui o `FakeOriginClient`, que os scripts importavam e não existia. O `ResilientOriginClient` não foi mexido, porque o CR-03 fica para a etapa do endpoint.

```python
class StaticOriginClient:
    """Origem falsa em memória para avaliação e testes (substitui o FakeOriginClient
    que os scripts de avaliação importavam e não existia - CR-02).

    `state` mapeia mentor_id -> OriginMentorStatus. Mentores fora do mapa são
    tratados como ausentes na origem.
    """

    def __init__(self, state: dict[str, OriginMentorStatus], fail: bool = False) -> None:
        self.state = state
        self.fail = fail
        self.calls = 0

    def revalidate_batch(self, mentor_ids: list[str]) -> dict[str, OriginMentorStatus]:
        self.calls += 1
        if self.fail:
            raise OriginServiceUnavailableError("StaticOriginClient configurado para falhar.")
        return {mid: self.state[mid] for mid in mentor_ids if mid in self.state}
```

---

## 5. CR-02: avaliação

### `eval/run_eval.py` (novo; apaga `evaluate_hybrid.py`, `evaluate_scoring.py` e `seed_and_baseline.py`)

Um comando faz tudo: carrega os mentores pelo **indexer real**, roda o baseline SQL no próprio script (não há mais 0,53 fixo), roda o mesmo `rank_candidates` da API, mede P@k, R@k, MRR e **nDCG@k**, aponta mentores proibidos no top-k, confere se duas execuções dão o mesmo resultado e, com `--sweep-threshold`, varre o limiar do CR-07.

```python
"""Avaliação reprodutível do matchmaking (CR-02 / CR-07).

Um comando faz tudo: carrega os mentores pelo indexer real, roda o baseline SQL e o
pipeline híbrido (o mesmo rank_candidates da API) e imprime as métricas.

    python -m eval.run_eval --reset                 # e5 (padrão)
    EMBEDDING_PROVIDER=hashing python -m eval.run_eval --reset
    python -m eval.run_eval --reset --sweep-threshold   # calibra o limiar (CR-07)
    python -m eval.run_eval --reset --out eval/results.json

--reset APAGA mentors_index e processed_events do banco em EVAL_DATABASE_URL
(ou DATABASE_URL). Use um banco de desenvolvimento.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from app.config import ALGORITHM_VERSION, DATABASE_URL, OPERATIONAL_FIT_THRESHOLD, SCORE_WEIGHTS
from app.embeddings import get_embedding_provider
from app.indexer import upsert_mentor_event
from app.matcher import rank_candidates
from app.origin_client import OriginMentorStatus, StaticOriginClient
from app.reindex import reindex
from app.schemas import MatchRequestCreate, MentorProfileEvent

DATASET_PATH = Path(__file__).parent / "dataset.json"

BASELINE_SQL = """
    SELECT mentor_id
    FROM mentors_index
    WHERE is_active = TRUE
      AND language = %(language)s
      AND (format = %(format)s OR format = 'hibrido')
      AND experience_years >= %(min_experience_years)s
    ORDER BY
      COALESCE(cardinality(ARRAY(
          SELECT unnest(skills) INTERSECT SELECT unnest(%(tags)s::text[])
      )), 0) DESC,
      experience_years DESC,
      current_load ASC,
      mentor_id ASC
    LIMIT %(limit)s;
"""


# ---------------------------------------------------------------- métricas
def precision_at_k(pred: list[str], rel: set[str], k: int) -> float:
    return len(set(pred[:k]) & rel) / k


def recall_at_k(pred: list[str], rel: set[str], k: int) -> float:
    return len(set(pred[:k]) & rel) / len(rel) if rel else 0.0


def reciprocal_rank(pred: list[str], rel: set[str]) -> float:
    for i, mid in enumerate(pred, start=1):
        if mid in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(pred: list[str], rel: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, mid in enumerate(pred[:k], start=1) if mid in rel)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / ideal if ideal else 0.0


# ---------------------------------------------------------------- carga
def load_mentors(conn_url: str, mentors: list[dict], reset: bool) -> None:
    if reset:
        with psycopg.connect(conn_url) as conn:
            conn.execute("TRUNCATE mentors_index, processed_events;")
            conn.commit()
    provider = get_embedding_provider()
    for m in mentors:
        event = MentorProfileEvent(event_id=f"eval-{m['mentor_id']}-v1", version=1, **m)
        upsert_mentor_event(event, provider=provider, database_url=conn_url)
    # Sem --reset, garante que vetores de outro modelo sejam recalculados.
    reindex(conn_url)


def build_origin(data: dict) -> StaticOriginClient:
    state = {
        m["mentor_id"]: OriginMentorStatus(
            mentor_id=m["mentor_id"],
            is_active=m["is_active"],
            available_slots=max(0, m["max_load"] - m["current_load"]),
        )
        for m in data["mentors"]
    }
    for mid, ov in data.get("origin_overrides", {}).items():
        state[mid] = OriginMentorStatus(
            mentor_id=mid, is_active=ov["is_active"], available_slots=ov["available_slots"]
        )
    return StaticOriginClient(state)


# ---------------------------------------------------------------- execução
def run_baseline(conn: psycopg.Connection, tc: dict) -> list[str]:
    req = tc["request"]
    with conn.cursor() as cur:
        cur.execute(
            BASELINE_SQL,
            {
                "tags": req["tags"],
                "language": req["filters"]["language"],
                "format": req["filters"]["format"],
                "min_experience_years": req["filters"]["min_experience_years"],
                "limit": req["limit"],
            },
        )
        return [r[0] for r in cur.fetchall()]


def run_hybrid(conn, tc, origin, threshold=None) -> list[str]:
    payload = MatchRequestCreate(**tc["request"])
    outcome = rank_candidates(conn, payload, origin, fit_threshold=threshold)
    return [c.mentor_id for c in outcome.selected]


def score_cases(test_cases: list[dict], predictions: dict[str, list[str]]) -> dict:
    per_case, agg = [], {"p": [], "r": [], "rr": [], "ndcg": []}
    violations = 0
    order_failures = 0
    for tc in test_cases:
        k = tc["request"]["limit"]
        pred = predictions[tc["case_id"]]
        rel = set(tc["expected_mentor_ids"])
        forbidden = sorted(set(pred) & set(tc.get("forbidden_mentor_ids", [])))
        violations += len(forbidden)
        order_ok = None
        if "expected_order" in tc:
            exp = tc["expected_order"]
            got = [m for m in pred if m in exp]
            order_ok = got == exp
            order_failures += 0 if order_ok else 1
        row = {"case_id": tc["case_id"], "predicted": pred, "forbidden_hits": forbidden, "order_ok": order_ok}
        if rel:
            row.update(
                p=precision_at_k(pred, rel, k),
                r=recall_at_k(pred, rel, k),
                rr=reciprocal_rank(pred, rel),
                ndcg=ndcg_at_k(pred, rel, k),
            )
            for key in agg:
                agg[key].append(row[key])
        per_case.append(row)
    mean = {key: (sum(v) / len(v) if v else 0.0) for key, v in agg.items()}
    return {"cases": per_case, "mean": mean, "violations": violations, "order_failures": order_failures}


def fmt(mean: dict) -> str:
    return (
        f"P@k {mean['p']:.2f} | R@k {mean['r']:.2f} | MRR {mean['rr']:.2f} | nDCG@k {mean['ndcg']:.2f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reset", action="store_true", help="limpa o índice antes de carregar")
    parser.add_argument("--sweep-threshold", action="store_true", help="varre OPERATIONAL_FIT_THRESHOLD")
    parser.add_argument("--out", type=Path, help="grava os resultados em JSON")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    conn_url = os.getenv("EVAL_DATABASE_URL", DATABASE_URL)
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    cases = data["test_cases"]
    provider = get_embedding_provider()
    origin = build_origin(data)

    load_mentors(conn_url, data["mentors"], args.reset)

    with psycopg.connect(conn_url) as conn:
        register_vector(conn)
        baseline = score_cases(cases, {tc["case_id"]: run_baseline(conn, tc) for tc in cases})
        hybrid_preds = {tc["case_id"]: run_hybrid(conn, tc, origin) for tc in cases}
        hybrid = score_cases(cases, hybrid_preds)
        rerun = {tc["case_id"]: run_hybrid(conn, tc, origin) for tc in cases}
        deterministic = rerun == hybrid_preds

        sweep = []
        if args.sweep_threshold:
            for t in [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
                res = score_cases(cases, {tc["case_id"]: run_hybrid(conn, tc, origin, t) for tc in cases})
                sweep.append({"threshold": t, **res["mean"], "violations": res["violations"]})

    print(f"\n=== Avaliação {ALGORITHM_VERSION} | embedding={provider.model_name} ===")
    print(f"{len(data['mentors'])} mentores, {len(cases)} casos | limiar atual {OPERATIONAL_FIT_THRESHOLD}\n")
    for b, h in zip(baseline["cases"], hybrid["cases"]):
        flags = []
        if h["forbidden_hits"]:
            flags.append(f"PROIBIDO {h['forbidden_hits']}")
        if h["order_ok"] is False:
            flags.append("ORDEM")
        extra = f"  nDCG {h['ndcg']:.2f}" if "ndcg" in h else ""
        print(f"[{h['case_id']}] híbrido {h['predicted']}{extra} {' '.join(flags)}")
        if args.verbose:
            print(f"         baseline {b['predicted']}")
    print("\n------------------------------------------------------------------")
    print(f"Baseline SQL : {fmt(baseline['mean'])} | proibidos {baseline['violations']}")
    print(f"Híbrido      : {fmt(hybrid['mean'])} | proibidos {hybrid['violations']}")
    print(f"Delta P@k    : {hybrid['mean']['p'] - baseline['mean']['p']:+.2f}")
    print(f"Determinístico (2 execuções iguais): {'sim' if deterministic else 'NÃO'}")
    print("Métricas médias só sobre casos com expected_mentor_ids não vazio.")
    print("------------------------------------------------------------------")
    if sweep:
        print("\nVarredura do limiar de atenuação (CR-07):")
        for s in sweep:
            print(f"  {s['threshold']:.2f} -> {fmt(s)} | proibidos {s['violations']}")

    if args.out:
        args.out.write_text(
            json.dumps(
                {
                    "algorithm_version": ALGORITHM_VERSION,
                    "embedding_model": provider.model_name,
                    "weights": SCORE_WEIGHTS.model_dump(),
                    "threshold": OPERATIONAL_FIT_THRESHOLD,
                    "baseline": baseline,
                    "hybrid": hybrid,
                    "deterministic": deterministic,
                    "sweep": sweep,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nResultados gravados em {args.out}")


if __name__ == "__main__":
    main()
```

### `eval/dataset.json` (acréscimos)

São 6 mentores novos (m_009 a m_014), um bloco `origin_overrides` e 5 casos difíceis: Java × JavaScript (tc_06), sinônimo sem palavra em comum (tc_07), mentora suspensa na origem mas ativa no índice (tc_08), vaga zerada (tc_09) e empate entre perfis idênticos (tc_10). O arquivo completo está no zip. Os casos novos são:

```json
{
  "mentors_novos": [
    {
      "mentor_id": "m_009",
      "name": "Paula Ribeiro",
      "bio": "Desenvolvedora Fullstack JavaScript com Node.js, Express e Vue, criação de APIs REST e aplicações web.",
      "skills": [
        "javascript",
        "nodejs",
        "express",
        "vue",
        "frontend"
      ],
      "language": "pt-BR",
      "format": "online",
      "experience_years": 7,
      "current_load": 0,
      "max_load": 3,
      "availability_slots": [
        "SEG_NOITE",
        "QUA_NOITE"
      ],
      "is_active": true
    },
    {
      "mentor_id": "m_010",
      "name": "Eduardo Lima",
      "bio": "Especialista em JVM e ecossistema Spring: tuning de garbage collector, Kotlin no backend e migração de monólitos.",
      "skills": [
        "jvm",
        "spring",
        "kotlin",
        "backend"
      ],
      "language": "pt-BR",
      "format": "online",
      "experience_years": 10,
      "current_load": 1,
      "max_load": 3,
      "availability_slots": [
        "SEG_NOITE"
      ],
      "is_active": true
    },
    {
      "mentor_id": "m_011",
      "name": "Sofia Prado",
      "bio": "Engenheira de Segurança de Aplicações, threat modeling, OWASP Top 10 e revisão segura de código.",
      "skills": [
        "seguranca",
        "appsec",
        "owasp",
        "threat-modeling"
      ],
      "language": "pt-BR",
      "format": "online",
      "experience_years": 8,
      "current_load": 0,
      "max_load": 3,
      "availability_slots": [
        "QUA_NOITE"
      ],
      "is_active": true
    },
    {
      "mentor_id": "m_012",
      "name": "Diego Martins",
      "bio": "Engenheiro DevOps e SRE com Kubernetes, Docker, pipelines de CI/CD e observabilidade.",
      "skills": [
        "devops",
        "kubernetes",
        "docker",
        "ci-cd",
        "observabilidade"
      ],
      "language": "pt-BR",
      "format": "online",
      "experience_years": 7,
      "current_load": 1,
      "max_load": 3,
      "availability_slots": [
        "TER_NOITE"
      ],
      "is_active": true
    },
    {
      "mentor_id": "m_013",
      "name": "Ana Torres",
      "bio": "Desenvolvedora mobile Android com Kotlin e Jetpack Compose, publicação na Play Store.",
      "skills": [
        "android",
        "kotlin",
        "mobile"
      ],
      "language": "pt-BR",
      "format": "online",
      "experience_years": 6,
      "current_load": 0,
      "max_load": 3,
      "availability_slots": [
        "SEX_TARDE"
      ],
      "is_active": true
    },
    {
      "mentor_id": "m_014",
      "name": "Bruno Teixeira",
      "bio": "Desenvolvedor mobile Android com Kotlin e Jetpack Compose, publicação na Play Store.",
      "skills": [
        "android",
        "kotlin",
        "mobile"
      ],
      "language": "pt-BR",
      "format": "online",
      "experience_years": 6,
      "current_load": 0,
      "max_load": 3,
      "availability_slots": [
        "SEX_TARDE"
      ],
      "is_active": true
    }
  ],
  "origin_overrides": {
    "m_011": {
      "is_active": false,
      "available_slots": 3,
      "note": "suspensa na origem, ativa no índice (evento atrasado)"
    }
  },
  "test_cases_novos": [
    {
      "case_id": "tc_06",
      "description": "Java x JavaScript: no top-2 de um pedido de backend Java não pode entrar a mentora de JavaScript",
      "request": {
        "mentee_need_text": "Quero aprofundar backend Java com Spring e boas práticas de APIs.",
        "tags": [
          "java",
          "spring"
        ],
        "filters": {
          "language": "pt-BR",
          "format": "online",
          "availability_slots": [
            "SEG_NOITE"
          ],
          "min_experience_years": 5
        },
        "limit": 2
      },
      "expected_mentor_ids": [
        "m_001",
        "m_010"
      ],
      "forbidden_mentor_ids": [
        "m_009"
      ]
    },
    {
      "case_id": "tc_07",
      "description": "Sinônimo sem palavra em comum: 'coleta de lixo / máquina virtual' deve achar o especialista em JVM e garbage collector",
      "request": {
        "mentee_need_text": "Preciso de ajuda com ajuste fino da coleta de lixo e desempenho da máquina virtual em produção.",
        "tags": [],
        "filters": {
          "language": "pt-BR",
          "format": "online",
          "availability_slots": [],
          "min_experience_years": 5
        },
        "limit": 3
      },
      "expected_mentor_ids": [
        "m_010"
      ]
    },
    {
      "case_id": "tc_08",
      "description": "Mentora suspensa na origem não pode aparecer (índice ainda diz ativa)",
      "request": {
        "mentee_need_text": "Preciso de mentoria em segurança de aplicações e revisão de código seguro.",
        "tags": [
          "seguranca",
          "appsec"
        ],
        "filters": {
          "language": "pt-BR",
          "format": "online",
          "availability_slots": [],
          "min_experience_years": 3
        },
        "limit": 3
      },
      "expected_mentor_ids": [],
      "forbidden_mentor_ids": [
        "m_011",
        "m_008"
      ]
    },
    {
      "case_id": "tc_09",
      "description": "Vaga zerada: m_005 (cloud) sem vagas, deve cair para m_012",
      "request": {
        "mentee_need_text": "Quero aprender infraestrutura como código, Docker e observabilidade em cloud.",
        "tags": [
          "devops",
          "docker",
          "observabilidade"
        ],
        "filters": {
          "language": "pt-BR",
          "format": "online",
          "availability_slots": [
            "TER_NOITE"
          ],
          "min_experience_years": 4
        },
        "limit": 3
      },
      "expected_mentor_ids": [
        "m_012"
      ],
      "forbidden_mentor_ids": [
        "m_005"
      ]
    },
    {
      "case_id": "tc_10",
      "description": "Empate: dois perfis idênticos devem sair em ordem estável (desempate por mentor_id)",
      "request": {
        "mentee_need_text": "Quero começar a desenvolver apps Android com Kotlin.",
        "tags": [
          "android",
          "kotlin"
        ],
        "filters": {
          "language": "pt-BR",
          "format": "online",
          "availability_slots": [
            "SEX_TARDE"
          ],
          "min_experience_years": 3
        },
        "limit": 3
      },
      "expected_mentor_ids": [
        "m_013",
        "m_014"
      ],
      "expected_order": [
        "m_013",
        "m_014"
      ]
    }
  ]
}
```

### `eval/__init__.py` (novo, vazio)

Permite rodar `python -m eval.run_eval`.

### Resultado com o dublê de hashing (rodado aqui)

```text
=== Avaliação v0.5.0-e5-hybrid-rrf | embedding=test-hashing-ngrams ===
14 mentores, 10 casos | limiar atual 0.25

[tc_01] híbrido ['m_001', 'm_002', 'm_010']  nDCG 0.61 
[tc_02] híbrido ['m_007', 'm_001', 'm_012']  nDCG 1.00 
[tc_03] híbrido ['m_002', 'm_012', 'm_007']  nDCG 0.92 
[tc_04] híbrido ['m_003', 'm_012', 'm_007']  nDCG 1.00 
[tc_05] híbrido ['m_004', 'm_001', 'm_002']  nDCG 1.00 
[tc_06] híbrido ['m_010', 'm_001']  nDCG 1.00 
[tc_07] híbrido ['m_003', 'm_002', 'm_009']  nDCG 0.00 
[tc_08] híbrido ['m_009', 'm_007', 'm_002'] 
[tc_09] híbrido ['m_012', 'm_002', 'm_007']  nDCG 1.00 
[tc_10] híbrido ['m_013', 'm_014', 'm_010']  nDCG 1.00 

------------------------------------------------------------------
Baseline SQL : P@k 0.52 | R@k 0.94 | MRR 0.87 | nDCG@k 0.85 | proibidos 2
Híbrido      : P@k 0.48 | R@k 0.83 | MRR 0.89 | nDCG@k 0.84 | proibidos 0
Delta P@k    : -0.04
Determinístico (2 execuções iguais): sim
Métricas médias só sobre casos com expected_mentor_ids não vazio.
------------------------------------------------------------------
```

Com o hashing, o híbrido não supera o baseline em precisão e erra o caso de sinônimo (tc_07), como esperado. Os números do e5 precisam ser gerados aí (seção 9) e lançados na tabela da ADR-002.

---

## 6. CR-14: empacotamento

### `Dockerfile` (novo)

Instala o torch CPU antes do resto, para não baixar ~2 GB de CUDA, e baixa o modelo na build, então o container sobe sem acesso ao Hugging Face. Roda sem root, na porta 8083, que é a que o Mentorship espera.

```dockerfile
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
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8083"]
```

### `docker-compose.yml` (substitui o arquivo inteiro)

Adiciona o serviço `matchmaking`, que sobe depois do banco estar saudável e tem healthcheck próprio em `/health`.

```yaml
services:
  db:
    image: pgvector/pgvector:pg16
    container_name: matchmaking_db
    environment:
      POSTGRES_USER: matchmaker
      POSTGRES_PASSWORD: password
      POSTGRES_DB: matchmaking
    ports:
      - "5433:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./migrations:/docker-entrypoint-initdb.d:ro
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U matchmaker -d matchmaking"]
      interval: 5s
      timeout: 5s
      retries: 5

  matchmaking:
    build: .
    container_name: matchmaking_service
    depends_on:
      db:
        condition: service_healthy
    environment:
      DATABASE_URL: postgresql://matchmaker:password@db:5432/matchmaking
      EMBEDDING_PROVIDER: e5
      # Pesos e limiar podem ser sobrescritos aqui (CR-06 / CR-07):
      # MATCH_WEIGHT_SEMANTIC_SIMILARITY: "0.35"
      # OPERATIONAL_FIT_THRESHOLD: "0.25"
    ports:
      - "8083:8083"
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8083/health').status==200 else 1)"]
      interval: 10s
      timeout: 5s
      retries: 5

volumes:
  pgdata:
```

### `requirements.txt` e `requirements-dev.txt`

Uma correção ao CR-14: **`httpx2` não é erro de digitação.** É o cliente HTTP que o Starlette 1.x pede para o `TestClient`. Ao rodar os testes aqui com `httpx`, o Starlette avisou para instalar `httpx2`. Como o código da aplicação não o importa, ele saiu do `requirements.txt` e foi para o `requirements-dev.txt`, junto com `pytest` e `testcontainers`.

```text
# requirements.txt
fastapi>=0.115.0
uvicorn[standard]>=0.34.0
pydantic>=2.10.0
psycopg[binary]>=3.2.4
pgvector>=0.3.6
numpy>=2.2.0
# CR-01: embeddings reais (intfloat/multilingual-e5-small). Puxa o torch;
# no Docker o torch CPU é instalado antes para não baixar as libs CUDA.
sentence-transformers>=3.3.0
```

```text
# requirements-dev.txt
-r requirements.txt
pytest>=8.3.0
# Cliente HTTP do TestClient. httpx2 é o pacote que o Starlette 1.x pede
# (não é erro de digitação); httpx cobre versões antigas do Starlette.
httpx2>=2.0.0
httpx>=0.28.0
# Postgres descartável nos testes com banco quando TEST_DATABASE_URL não está definido.
testcontainers[postgres]>=4.8.0
```

### `.gitignore` (novo) e limpeza do repositório

```gitignore
# Ambientes e caches
.venv/
venv/
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
.coverage
htmlcov/

# Modelos baixados (sentence-transformers / Hugging Face)
.cache/
models/

# Configuração local
.env
.env.*
!.env.example

# IDE / SO
.idea/
.vscode/
.DS_Store
```

Além disso, foram removidos o arquivo vazio `doc` e os 10 `.pyc` de `app/__pycache__`, que estavam versionados:

```bash
git rm doc
git rm -r --cached app/__pycache__
```

### `pytest.ini` (novo)

```ini
[pytest]
testpaths = tests
addopts = -ra
```

---

## 7. CR-16: testes

São 24 testes em quatro arquivos. Os que precisam de banco criam os próprios dados num Postgres descartável e usam o dublê de embedding. A origem falsa cobre sucesso, mentor sem vaga (m_005), inativo (m_008), ausente na origem e falha com fallback.

### `tests/conftest.py` (novo)

Escolhe o banco nesta ordem: `TEST_DATABASE_URL` (cria um banco temporário, aplica as migrations e apaga no fim), depois testcontainers com Docker. Se nenhum dos dois estiver disponível, pula os testes de banco e mostra o motivo.

```python
"""Infra de testes (CR-16).

- Testes unitários não precisam de banco nem de modelo.
- Testes marcados com `db` usam um Postgres descartável, nesta ordem:
    1. TEST_DATABASE_URL (servidor com pgvector): cria um banco temporário, aplica as
       migrations e apaga o banco no fim;
    2. testcontainers + Docker: sobe pgvector/pgvector:pg16;
    3. nenhum dos dois: os testes `db` são pulados (com o motivo).
- Os testes usam o embedding de hashing (dublê). O e5 tem teste próprio (marca `e5`).
"""
import os
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Precisa vir antes de qualquer import de app.*: config lê o ambiente no import.
os.environ.setdefault("EMBEDDING_PROVIDER", "hashing")

_STATE: dict = {}


def _apply_migrations(url: str) -> None:
    import psycopg

    with psycopg.connect(url, autocommit=True) as conn:
        for sql_file in sorted((ROOT / "migrations").glob("*.sql")):
            conn.execute(sql_file.read_text(encoding="utf-8"))


def _setup_database() -> str | None:
    import psycopg
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    admin_url = os.getenv("TEST_DATABASE_URL")
    if admin_url:
        name = f"mm_test_{uuid.uuid4().hex[:8]}"
        with psycopg.connect(admin_url, autocommit=True) as conn:
            conn.execute(f'CREATE DATABASE "{name}";')
        params = conninfo_to_dict(admin_url)
        params["dbname"] = name
        _STATE["drop"] = (admin_url, name)
        return make_conninfo(**params)

    try:
        from testcontainers.postgres import PostgresContainer
    except ImportError:
        _STATE["skip"] = "defina TEST_DATABASE_URL ou instale testcontainers[postgres]"
        return None
    try:
        container = PostgresContainer("pgvector/pgvector:pg16", driver=None)
        container.start()
    except Exception as exc:  # Docker ausente ou parado
        _STATE["skip"] = f"Docker indisponível para testcontainers ({type(exc).__name__})"
        return None
    _STATE["container"] = container
    return container.get_connection_url()


def pytest_configure(config):
    config.addinivalue_line("markers", "db: precisa de Postgres com pgvector")
    config.addinivalue_line("markers", "e5: baixa e roda o modelo multilingual-e5-small")
    url = _setup_database()
    if url:
        _apply_migrations(url)
        os.environ["DATABASE_URL"] = url
        _STATE["url"] = url


def pytest_unconfigure(config):
    if "container" in _STATE:
        _STATE["container"].stop()
    if "drop" in _STATE:
        import psycopg

        admin_url, name = _STATE["drop"]
        with psycopg.connect(admin_url, autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE);')


def pytest_collection_modifyitems(config, items):
    if "url" in _STATE:
        return
    skip = pytest.mark.skip(reason=_STATE.get("skip", "sem banco de teste"))
    for item in items:
        if "db" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def db_url() -> str:
    return _STATE["url"]


@pytest.fixture
def clean_db(db_url):
    import psycopg

    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute(
            "TRUNCATE mentors_index, processed_events, match_requests, "
            "match_decisions, match_discards, match_feedback CASCADE;"
        )
    return db_url


def mentor_event(mentor_id: str, version: int = 1, event_id: str | None = None, **overrides):
    from app.schemas import MentorProfileEvent

    base = dict(
        mentor_id=mentor_id,
        name=f"Mentor {mentor_id}",
        bio="Backend Java com Spring Boot, microsserviços e Kafka.",
        skills=["java", "spring-boot", "microsservicos"],
        language="pt-BR",
        format="online",
        experience_years=8,
        current_load=0,
        max_load=3,
        availability_slots=["SEG_NOITE"],
        is_active=True,
    )
    base.update(overrides)
    return MentorProfileEvent(
        event_id=event_id or f"{mentor_id}-v{version}", version=version, **base
    )
```

### `tests/test_embeddings.py` (novo)

É o critério de aceite do CR-01: cinco trios (consulta, sinônimo sem palavra em comum, texto sem relação) em que o sinônimo precisa pontuar bem acima. Esses testes rodam o e5 de verdade e são pulados se o modelo não estiver disponível.

```python
"""CR-01: provedor de embedding."""
import numpy as np
import pytest

from app.embeddings import (
    E5EmbeddingProvider,
    EmbeddingProvider,
    HashingEmbeddingProvider,
    cosine,
    mentor_passage_text,
    text_hash,
)


def test_hashing_provider_is_deterministic_and_normalized():
    p = HashingEmbeddingProvider()
    assert isinstance(p, EmbeddingProvider)
    v1, v2 = p.embed_passage("Java e Spring"), p.embed_passage("Java e Spring")
    assert v1 == v2
    assert len(v1) == 384
    assert np.isclose(np.linalg.norm(v1), 1.0, atol=1e-5)


def test_text_hash_changes_only_with_text():
    a = text_hash(mentor_passage_text("Bio X", ["java"]))
    assert a == text_hash(mentor_passage_text("Bio X ", [" java"]))
    assert a != text_hash(mentor_passage_text("Bio Y", ["java"]))


# Pares (consulta, texto relacionado sem palavras em comum, texto sem relação).
SEMANTIC_TRIPLES = [
    ("backend Java", "especialista em JVM e Spring", "confeitaria e bolos de chocolate"),
    ("liderança de equipes", "gestão de pessoas e times de tecnologia", "fotografia de paisagens"),
    ("aprendizado de máquina", "machine learning e redes neurais", "jardinagem de orquídeas"),
    ("infraestrutura em nuvem", "AWS, Terraform e Kubernetes", "receitas de culinária italiana"),
    ("coleta de lixo da máquina virtual", "tuning de garbage collector na JVM", "história da arte barroca"),
]


@pytest.fixture(scope="module")
def e5():
    pytest.importorskip("sentence_transformers")
    provider = E5EmbeddingProvider()
    try:
        provider.embed_query("aquecimento")
    except Exception as exc:  # sem rede / sem modelo em cache
        pytest.skip(f"modelo e5 indisponível: {exc}")
    return provider


@pytest.mark.e5
def test_e5_synonyms_score_well_above_unrelated(e5):
    """Pronto quando do CR-01: sinônimos bem acima de pares sem relação."""
    gaps = []
    for query, related, unrelated in SEMANTIC_TRIPLES:
        q = e5.embed_query(query)
        s_rel = cosine(q, e5.embed_passage(related))
        s_unrel = cosine(q, e5.embed_passage(unrelated))
        assert s_rel > s_unrel + 0.03, (query, s_rel, s_unrel)
        gaps.append(s_rel - s_unrel)
    assert sum(gaps) / len(gaps) > 0.05


@pytest.mark.e5
def test_e5_java_closer_to_jvm_than_to_unrelated(e5):
    q = e5.embed_query("backend Java")
    assert cosine(q, e5.embed_passage("especialista em JVM e Spring")) > cosine(
        q, e5.embed_passage("fotografia de casamentos")
    )


def test_hashing_double_is_not_semantic():
    """Documenta por que o hashing é só dublê: sinônimo sem n-grama em comum dá ~0."""
    p = HashingEmbeddingProvider()
    s = cosine(p.embed_query("backend Java"), p.embed_passage("especialista em JVM e Spring"))
    assert s < 0.2
```

### `tests/test_scoring.py` (novo)

```python
"""CR-05, CR-06, CR-07: scoring."""
import pytest

from app import config
from app.schemas import ScoreBreakdown, ScoreWeights
from app.scoring import (
    calculate_candidate_score,
    compute_availability_fit,
    compute_hybrid_relevance,
    compute_skills_overlap,
    compute_technical_fit,
    rescale_cosine,
)


def _score(**kw):
    base = dict(
        requested_tags=["java"],
        mentor_skills=["java"],
        cosine_sim=0.9,
        rrf_raw=2 / 61,
        experience_years=8,
        min_experience_years=5,
        available_slots=2,
        max_load=3,
        requested_slots=["SEG_NOITE"],
        mentor_slots=["SEG_NOITE"],
        requested_format="online",
        mentor_format="online",
        weights=ScoreWeights(),
        fit_threshold=0.25,
        attenuation=0.35,
    )
    base.update(kw)
    return calculate_candidate_score(**base)


def test_skills_overlap():
    assert compute_skills_overlap(["Java", "Kafka"], ["java"]) == 0.5
    assert compute_skills_overlap([], ["java"]) == 1.0


def test_rescale_cosine_is_absolute():
    assert rescale_cosine(0.70, floor=0.70) == 0.0
    assert rescale_cosine(1.0, floor=0.70) == 1.0
    assert rescale_cosine(0.85, floor=0.70) == pytest.approx(0.5)
    assert rescale_cosine(-0.2, floor=0.0) == 0.0


def test_hybrid_relevance_max_is_one():
    assert compute_hybrid_relevance(1.0, 2 / 61, 60) == pytest.approx(1.0)


def test_availability_fit_replaces_goal_alignment():
    assert compute_availability_fit(["SEG_NOITE"], ["SEG_NOITE"], "online", "online") == 1.0
    assert compute_availability_fit(["SEG_NOITE"], [], "online", "hibrido") == pytest.approx(0.17)
    _, breakdown = _score()
    assert "availability_fit" in breakdown.model_dump()
    assert "goal_alignment" not in breakdown.model_dump()


def test_breakdown_reads_legacy_goal_alignment_key():
    legacy = {"skills_overlap": 1, "semantic_similarity": 1, "seniority_fit": 1,
              "mentor_load": 1, "goal_alignment": 0.4}
    assert ScoreBreakdown(**legacy).availability_fit == 0.4


def test_technical_fit_without_tags_uses_only_semantics():
    assert compute_technical_fit([], 1.0, 0.70, 0.70) == 0.0
    assert compute_technical_fit(["java"], 1.0, 0.70, 0.70) == 0.5


def test_attenuation_applies_below_threshold_only():
    strong, _ = _score()
    weak, _ = _score(requested_tags=["rust"], cosine_sim=0.1)
    weak_no_att, _ = _score(requested_tags=["rust"], cosine_sim=0.1, fit_threshold=0.0)
    assert strong > weak
    assert weak < weak_no_att  # a atenuação derrubou os critérios operacionais


def test_rrf_position_does_not_trigger_attenuation():
    """CR-07: candidato tecnicamente forte não é atenuado só por estar mal no ranking RRF."""
    first, _ = _score(rrf_raw=2 / 61)
    last, _ = _score(rrf_raw=1 / 100)
    _, bd = _score(rrf_raw=1 / 100)
    op = (bd.seniority_fit * 0.15 + bd.mentor_load * 0.10 + bd.availability_fit * 0.10)
    sem = bd.skills_overlap * 0.30 + bd.semantic_similarity * 0.35
    assert last == pytest.approx(round(sem + op, 4), abs=1e-4)
    assert first > last


def test_weights_single_source_and_env_override(monkeypatch):
    assert config.load_score_weights() == ScoreWeights()
    monkeypatch.setenv("MATCH_WEIGHT_SEMANTIC_SIMILARITY", "0.5")
    monkeypatch.setenv("MATCH_WEIGHT_AVAILABILITY_FIT", "0")
    w = config.load_score_weights()
    assert w.semantic_similarity == 0.5 and w.availability_fit == 0.0


def test_weights_reject_all_zero():
    with pytest.raises(ValueError):
        ScoreWeights(skills_overlap=0, semantic_similarity=0, seniority_fit=0,
                     mentor_load=0, availability_fit=0)


def test_score_in_unit_interval():
    total, _ = _score()
    assert 0.0 <= total <= 1.0
```

### `tests/test_indexer.py` (novo)

Cobre evento aplicado, duplicado e antigo, recálculo do vetor só quando o texto muda e quatro threads com o mesmo `event_id`, que antes davam erro 500.

```python
"""CR-01 / CR-08 (indexer) / CR-16: ingestão de eventos contra Postgres descartável."""
import threading

import psycopg
import pytest

from app.embeddings import HashingEmbeddingProvider
from app.indexer import upsert_mentor_event
from tests.conftest import mentor_event

pytestmark = pytest.mark.db


class CountingProvider(HashingEmbeddingProvider):
    def __init__(self):
        super().__init__()
        self.passages = 0

    def embed_passage(self, text):
        self.passages += 1
        return super().embed_passage(text)


def _row(url, mentor_id):
    with psycopg.connect(url) as conn:
        return conn.execute(
            "SELECT version, embedding_model, text_hash, current_load FROM mentors_index WHERE mentor_id=%s",
            (mentor_id,),
        ).fetchone()


def test_applied_then_duplicate_then_stale(clean_db):
    p = CountingProvider()
    assert upsert_mentor_event(mentor_event("m_1", 2), p).status == "applied"
    assert upsert_mentor_event(mentor_event("m_1", 2), p).status == "duplicate_ignored"
    old = upsert_mentor_event(mentor_event("m_1", 1), p)
    assert old.status == "stale_version_ignored"
    assert p.passages == 1  # nem duplicado nem antigo chamam o modelo
    version, model, text_hash, _ = _row(clean_db, "m_1")
    assert version == 2 and model == p.model_name and len(text_hash) == 64


def test_embedding_only_recomputed_when_text_changes(clean_db):
    p = CountingProvider()
    upsert_mentor_event(mentor_event("m_2", 1), p)
    r = upsert_mentor_event(mentor_event("m_2", 2, current_load=2), p)  # só carga mudou
    assert r.status == "applied" and r.embedding_recomputed is False
    assert p.passages == 1
    assert _row(clean_db, "m_2")[3] == 2
    r = upsert_mentor_event(mentor_event("m_2", 3, bio="Agora mentora de Go e gRPC."), p)
    assert r.embedding_recomputed is True and p.passages == 2


def test_concurrent_duplicate_event_does_not_500(clean_db):
    """Antes: SELECT + INSERT corriam e o UNIQUE estourava. Agora: um aplica, o outro é duplicado."""
    results, errors = [], []
    barrier = threading.Barrier(4)

    def worker():
        barrier.wait()
        try:
            results.append(upsert_mentor_event(mentor_event("m_3", 1, event_id="same"), HashingEmbeddingProvider()).status)
        except Exception as exc:  # pragma: no cover - é o que o teste quer evitar
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert sorted(results) == ["applied"] + ["duplicate_ignored"] * 3
```

### `tests/test_matchmaking_e2e.py` (substitui o arquivo inteiro)

```python
"""CR-16: e2e com banco descartável e dados criados pelo próprio teste."""
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app import matcher
from app.indexer import upsert_mentor_event
from app.origin_client import OriginMentorStatus, StaticOriginClient
from tests.conftest import mentor_event

pytestmark = pytest.mark.db

MENTORS = {
    "m_001": dict(bio="Staff Backend Engineer, Java, Kafka e arquitetura de microsserviços.",
                  skills=["java", "microsservicos", "arquitetura"], experience_years=9, current_load=1),
    "m_005": dict(bio="Arquiteto Java e microsserviços, muito experiente.",
                  skills=["java", "microsservicos", "arquitetura"], experience_years=10, current_load=3),
    "m_008": dict(bio="Especialista em Java, segurança e arquitetura.",
                  skills=["java", "arquitetura"], experience_years=10),
    "m_004": dict(bio="Frontend React e TypeScript.", skills=["react", "typescript"], experience_years=7),
}

# Fonte da verdade: m_005 sem vagas, m_008 suspenso, m_004 ausente da origem.
ORIGIN = {
    "m_001": OriginMentorStatus("m_001", True, 2),
    "m_005": OriginMentorStatus("m_005", True, 0),
    "m_008": OriginMentorStatus("m_008", False, 2),
}

PAYLOAD = {
    "mentee_need_text": "Preciso evoluir na arquitetura de microsserviços com Java.",
    "tags": ["java", "microsservicos", "arquitetura"],
    "filters": {"language": "pt-BR", "format": "online", "availability_slots": ["SEG_NOITE"],
                "min_experience_years": 5},
    "limit": 3,
    "include_explanation": True,
}


@pytest.fixture
def api(clean_db, monkeypatch):
    for mid, data in MENTORS.items():
        upsert_mentor_event(mentor_event(mid, **data))
    origin = StaticOriginClient(ORIGIN)
    monkeypatch.setattr(matcher, "ResilientOriginClient", lambda: origin)
    from app.main import app

    with TestClient(app) as client:
        yield client, origin


def test_health_checks_database(api):
    client, _ = api
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["database"] == "up"
    assert body["version"] == "0.5.0"


def test_excludes_no_slots_inactive_and_missing_and_audits_discards(api):
    client, _ = api
    r = client.post("/match-requests", json=PAYLOAD, headers={"Idempotency-Key": str(uuid4())})
    assert r.status_code == 202
    req_id = r.json()["match_request_id"]

    body = client.get(f"/match-requests/{req_id}").json()
    assert body["status"] == "completed"
    assert body["revalidation_status"] == "validated"
    ids = [c["mentor_id"] for c in body["candidates"]]
    assert ids == ["m_001"]
    assert "availability_fit" in body["candidates"][0]["score_breakdown"]

    discards = {d["mentor_id"]: d["reason"] for d in client.get(f"/match-requests/{req_id}/discards").json()}
    assert discards["m_005"] == "no_slots"
    assert discards["m_008"] == "inactive"
    assert discards.get("m_004") in (None, "missing_in_origin")  # só se a busca o trouxe

    audit = client.get("/decisions/m_001").json()
    assert audit[0]["weights"]["semantic_similarity"] == pytest.approx(0.35)


def test_idempotency_key_returns_same_request(api):
    client, _ = api
    key = str(uuid4())
    a = client.post("/match-requests", json=PAYLOAD, headers={"Idempotency-Key": key}).json()
    b = client.post("/match-requests", json=PAYLOAD, headers={"Idempotency-Key": key}).json()
    assert a["match_request_id"] == b["match_request_id"]


def test_origin_failure_falls_back_to_local_capacity(api):
    client, origin = api
    origin.fail = True
    req_id = client.post("/match-requests", json=PAYLOAD).json()["match_request_id"]
    body = client.get(f"/match-requests/{req_id}").json()
    assert body["status"] == "completed"
    assert body["revalidation_status"] == "unrevalidated"
    ids = [c["mentor_id"] for c in body["candidates"]]
    assert "m_005" not in ids  # local: current_load 3 de 3


def test_ranking_is_deterministic_on_ties(clean_db):
    import psycopg
    from pgvector.psycopg import register_vector
    from app.schemas import MatchRequestCreate

    for mid in ("m_b", "m_a"):
        upsert_mentor_event(mentor_event(mid))
    origin = StaticOriginClient({m: OriginMentorStatus(m, True, 2) for m in ("m_a", "m_b")})
    with psycopg.connect(clean_db) as conn:
        register_vector(conn)
        runs = [
            [c.mentor_id for c in matcher.rank_candidates(conn, MatchRequestCreate(**PAYLOAD), origin).selected]
            for _ in range(3)
        ]
    assert runs[0] == ["m_a", "m_b"] and all(r == runs[0] for r in runs)
```

---

## 8. CR-17: documentação

Os textos completos estão no zip (`docs/ADRs.md`, `docs/one-pager.md`, `README.md`). O que mudou:

- **ADR-002:** registra que até a v0.4.0 o vetor era hashing, que o "MRR 1,00" não era reproduzível e por quê, e traz uma tabela de resultados com a linha do e5 para preencher.
- **ADR-004:** status "Em revisão". Registra que o breaker conta tentativas, não pedidos, e corrige a regra para "3 pedidos consecutivos com falha". A revisão completa fica para a etapa do endpoint.
- **ADR-005:** `availability_fit`, pesos por ambiente, limiar calibrável sobre sinais absolutos e `match_discards`.
- **One-pager:** responsabilidades reais (sem LLM e sem alocação), alocação atribuída ao Mentorship, pesos e fórmula iguais aos do código e endpoints atuais.
- **README:** versão 0.5.0, Docker, testes, avaliação e tabela de variáveis de ambiente.

---

## 9. Revisão e roteiro de testes

### O que foi verificado aqui

- Migrations 001 → 003 aplicadas em sequência num Postgres 16 com pgvector.
- `pytest` com `TEST_DATABASE_URL`: **22 passaram, 2 pulados** (os do e5).
- `python -m eval.run_eval --reset` com o dublê, duas vezes com o mesmo resultado.

### O que não foi verificado e precisa rodar aí

1. O modelo e5 de verdade (download bloqueado aqui): `pytest -m e5` e a avaliação.
2. A build do `Dockerfile` e o `docker compose up` (não havia Docker aqui).
3. A calibração do limiar do CR-07 com o e5.

### Passo a passo

```bash
# 0. Numa branch nova do seu repositório
git checkout -b correcoes-v0.5.0
git apply /caminho/matchmaking-v0.5.0.patch     # ou git am, ou descompacte o zip por cima

# 1. Ambiente
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements-dev.txt

# 2. Banco. Volume novo roda as 3 migrations sozinho.
docker compose down -v && docker compose up -d db
#    Para manter os dados atuais, aplique só a 003 e reindexe:
#    psql postgresql://matchmaker:password@localhost:5433/matchmaking -f migrations/003_corrections.sql
#    python -m app.reindex

# 3. Testes unitários + banco (testcontainers usa o Docker)
pytest
#    Sem testcontainers, use o banco do compose:
TEST_DATABASE_URL=postgresql://matchmaker:password@localhost:5433/postgres pytest

# 4. Critério de aceite do CR-01 (baixa ~470 MB na primeira vez)
pytest -m e5 -v

# 5. Avaliação com o e5 + calibração do limiar (CR-02 e CR-07)
python -m eval.run_eval --reset --sweep-threshold -v --out eval/results.json

# 6. Serviço completo em container
docker compose up --build
curl localhost:8083/health
```

### Como ler o resultado

- **Passo 4:** se um trio falhar, ajuste a frase do trio, não o limiar do teste. Se a média passar com folga, o CR-01 está aceito.
- **Passo 5:** o esperado é o e5 acertar tc_07 (sinônimo) e deixar m_009 fora do top-2 em tc_06. Escolha o menor limiar com o melhor nDCG e zero proibidos, grave em `OPERATIONAL_FIT_THRESHOLD` (padrão no `config.py` ou no compose) e lance a linha do e5 na tabela da ADR-002.
- **`EMBEDDING_COSINE_FLOOR`:** 0,70 é o valor típico do e5 para textos sem relação. Se a varredura mostrar `semantic_similarity` sempre perto de 0 ou de 1, meça o cosseno de alguns pares sem relação e ajuste.

### Pontos de atenção

- **Migração dos vetores:** sem `python -m app.reindex` (ou volume novo), os vetores antigos de hashing ficam misturados com consultas do e5, e a busca vetorial vira ruído.
- **Primeira chamada:** fora do Docker, o primeiro pedido baixa e carrega o modelo, o que leva alguns segundos.
- **Tamanho da imagem:** o torch CPU e o modelo somam perto de 1 GB.
- **Ficou de fora (CR-16):** o teste do circuit breaker, porque o `ResilientOriginClient` deve sair ou mudar na etapa do endpoint.

### Próxima etapa: endpoint compatível com o Mentorship

O provedor de embedding com cache por hash, o scoring e a trilha de auditoria já estão separados do endpoint antigo e podem ser reaproveitados. Falta uma busca sobre a lista `availableMentors` que chega no pedido, no lugar do índice alimentado por eventos, para expor `POST /api/v1/matchmaking` síncrono com `{mentorId, matchScore, confidence}`, JWT HS256 e erro `{status, error, message, path, timestamp}`. É nessa etapa que entram CR-03, CR-10, CR-12 e CR-13, como recomenda a análise integrada.
