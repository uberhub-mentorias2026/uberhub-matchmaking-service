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
