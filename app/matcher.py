"""Ranking síncrono sobre a lista availableMentors recebida no pedido.

Não há mais índice próprio nem revalidação na origem: a lista vem do Profile na hora
do pedido (só aprovados), então ela já é a fonte da verdade (CR-03).

Pipeline:
  1. Filtra a lista (status, autoindicação, duplicados, excluídos) e registra o motivo (CR-11).
  2. Consulta = expertise (+ description, se vier).
  3. Sinais absolutos por mentor: skills_overlap (expertise × areas), similaridade
     semântica (e5, cosseno reescalado) e cobertura lexical (palavras da consulta em
     areas/miniBio).
  4. Score = média ponderada dos sinais que se aplicam; RRF dos rankings vetorial e
     lexical desempata; mentorId fecha o desempate (determinístico).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from uuid import UUID, uuid4

import psycopg
from psycopg.types.json import Jsonb

from app.config import (
    ACCEPTED_MENTOR_STATUSES,
    ALGORITHM_VERSION,
    AUDIT_TOP_N,
    RRF_K,
    SCORE_WEIGHTS,
)
from app.embedding_cache import get_passage_vectors
from app.embeddings import EmbeddingProvider, cosine, get_embedding_provider, mentor_passage_text
from app.schemas import (
    AvailableMentor,
    DiscardedCandidate,
    MatchmakingRequest,
    RankedMentor,
    ScoreWeights,
)
from app.scoring import (
    build_breakdown,
    calculate_score,
    compute_lexical_coverage,
    compute_skills_overlap,
    rescale_cosine,
    rrf,
    tokens,
)

logger = logging.getLogger("matchmaking.matcher")


@dataclass
class RankingOutcome:
    ranked: list[RankedMentor]
    discarded: list[DiscardedCandidate]
    weights: ScoreWeights
    query_text: str
    embeddings_computed: int = 0
    eligible_ids: list[str] = field(default_factory=list)

    @property
    def best(self) -> RankedMentor | None:
        return self.ranked[0] if self.ranked else None


def build_query_text(request: MatchmakingRequest) -> str:
    parts = [", ".join(request.preferences.expertise)]
    if request.preferences.description:
        parts.append(request.preferences.description.strip())
    return ". ".join(p for p in parts if p).strip()


def filter_mentors(
    request: MatchmakingRequest,
) -> tuple[list[AvailableMentor], list[DiscardedCandidate]]:
    excluded = {m.strip() for m in request.excluded_mentor_ids if m and m.strip()}
    seen: set[str] = set()
    eligible: list[AvailableMentor] = []
    discarded: list[DiscardedCandidate] = []

    for mentor in request.available_mentors:
        mid = (mentor.mentor_id or "").strip()
        status = (mentor.status or "").strip()
        reason = None
        if not mid:
            reason = "invalid"
        elif mid in seen:
            reason = "duplicate"
        elif mid == request.mentee_id.strip():
            reason = "self_match"
        elif mid in excluded:
            reason = "excluded"
        elif status and status.upper() not in ACCEPTED_MENTOR_STATUSES:
            reason = "not_approved"

        if reason:
            discarded.append(
                DiscardedCandidate(mentor_id=mid or None, reason=reason, profile_status=status or None)
            )
            continue
        seen.add(mid)
        eligible.append(mentor.model_copy(update={"mentor_id": mid}))
    return eligible, discarded


def _rank_positions(values: dict[str, float], only_positive: bool = False) -> dict[str, int]:
    items = [(mid, v) for mid, v in values.items() if not only_positive or v > 0]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    return {mid: pos for pos, (mid, _) in enumerate(items, start=1)}


def rank_mentors(
    request: MatchmakingRequest,
    *,
    provider: EmbeddingProvider | None = None,
    weights: ScoreWeights | None = None,
    conn: psycopg.Connection | None = None,
) -> RankingOutcome:
    """Ranking completo, sem gravar auditoria. Mesmo caminho da API e da avaliação."""
    weights = weights or SCORE_WEIGHTS
    eligible, discarded = filter_mentors(request)
    query_text = build_query_text(request)
    outcome = RankingOutcome(
        ranked=[], discarded=discarded, weights=weights, query_text=query_text,
        eligible_ids=[m.mentor_id for m in eligible],
    )
    if not eligible:
        return outcome

    expertise = request.preferences.expertise
    query_tokens = tokens(query_text)

    cosines: dict[str, float] = {m.mentor_id: 0.0 for m in eligible}
    semantic: dict[str, float | None] = {m.mentor_id: None for m in eligible}
    if query_text:
        provider = provider or get_embedding_provider()
        q_vec = provider.embed_query(query_text)
        passages = [mentor_passage_text(m.mini_bio or "", m.areas) for m in eligible]
        vectors, outcome.embeddings_computed = get_passage_vectors(passages, provider, conn)
        for mentor, vec in zip(eligible, vectors):
            cos = cosine(q_vec, vec)
            cosines[mentor.mentor_id] = cos
            semantic[mentor.mentor_id] = rescale_cosine(cos, provider.cosine_floor)

    lexical = {
        m.mentor_id: compute_lexical_coverage(query_tokens, m.areas, m.mini_bio or "") for m in eligible
    }
    vec_rank = _rank_positions(cosines) if query_text else {}
    lex_rank = _rank_positions({k: v or 0.0 for k, v in lexical.items()}, only_positive=True)

    ranked: list[RankedMentor] = []
    for mentor in eligible:
        mid = mentor.mentor_id
        skills = compute_skills_overlap(expertise, mentor.areas)
        rrf_score = rrf([vec_rank.get(mid), lex_rank.get(mid)], RRF_K)
        total = calculate_score(skills=skills, semantic=semantic[mid], lexical=lexical[mid], weights=weights)
        ranked.append(
            RankedMentor(
                mentor_id=mid,
                rank=0,
                total_score=total,
                score_breakdown=build_breakdown(skills, semantic[mid], lexical[mid], cosines[mid], rrf_score),
            )
        )

    ranked.sort(key=lambda r: (-r.total_score, -r.score_breakdown.rrf, r.mentor_id))
    for pos, item in enumerate(ranked, start=1):
        item.rank = pos
    outcome.ranked = ranked
    return outcome


# --- Auditoria ----------------------------------------------------------------


def persist_audit(
    conn: psycopg.Connection,
    *,
    request_id: UUID,
    request: MatchmakingRequest,
    correlation_id: str | None,
    status: str,
    outcome: RankingOutcome | None,
    chosen_mentor_id: str | None,
    failure_reason: str | None,
    duration_ms: int,
) -> None:
    """Grava o pedido, os primeiros colocados e os descartados (CR-09, CR-11, CR-12)."""
    payload = request.model_dump(by_alias=True)
    result = [r.model_dump() for r in outcome.ranked[:AUDIT_TOP_N]] if outcome else []
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO match_requests (
                id, status, payload, result, algorithm_version, mentee_id, mentorship_id,
                correlation_id, chosen_mentor_id, failure_reason, duration_ms
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
            """,
            (
                request_id, status, Jsonb(payload), Jsonb(result), ALGORITHM_VERSION,
                request.mentee_id, request.mentorship_id, correlation_id, chosen_mentor_id,
                failure_reason, duration_ms,
            ),
        )
        if outcome is None:
            return
        weights_json = Jsonb(outcome.weights.model_dump())
        cur.executemany(
            """
            INSERT INTO match_decisions (
                id, match_request_id, mentor_id, rank_position,
                total_score, score_breakdown, algorithm_version, weights
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
            """,
            [
                (
                    uuid4(), request_id, r.mentor_id, r.rank, r.total_score,
                    Jsonb(r.score_breakdown.model_dump()), ALGORITHM_VERSION, weights_json,
                )
                for r in outcome.ranked[:AUDIT_TOP_N]
            ],
        )
        cur.executemany(
            """
            INSERT INTO match_discards (
                id, match_request_id, mentor_id, reason, profile_status, algorithm_version
            ) VALUES (%s, %s, %s, %s, %s, %s);
            """,
            [
                (uuid4(), request_id, d.mentor_id, d.reason, d.profile_status, ALGORITHM_VERSION)
                for d in outcome.discarded
            ],
        )
