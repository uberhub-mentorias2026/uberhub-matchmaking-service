import logging
import time
from contextlib import asynccontextmanager, contextmanager
from typing import Iterator
from uuid import UUID, uuid4

import psycopg
from fastapi import Depends, FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse
from pgvector.psycopg import register_vector

from app import config
from app.config import ALGORITHM_VERSION, DATABASE_URL, SERVICE_VERSION
from app.embeddings import get_embedding_provider
from app.errors import ApiError, install_error_handlers
from app.matcher import persist_audit, rank_mentors
from app.schemas import (
    DiscardedCandidate,
    ErrorResponse,
    MatchmakingRequest,
    MatchmakingResponse,
    MatchRequestAudit,
    MentorDecisionAudit,
)
from app.scoring import confidence_for
from app.security import Principal, require_roles

logger = logging.getLogger("matchmaking.api")

API_PREFIX = "/api/v1/matchmaking"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if config.EMBEDDING_WARMUP:
        try:
            get_embedding_provider().embed_query("aquecimento")
            logger.info("Modelo de embedding carregado.")
        except Exception:  # noqa: BLE001 - sobe mesmo assim; o erro aparece no 1º pedido
            logger.exception("Falha ao carregar o modelo de embedding na subida.")
    yield


app = FastAPI(
    title="UberHub Matchmaking Service",
    version=SERVICE_VERSION,
    lifespan=lifespan,
    description="Escolhe o mentor mais compatível entre os mentores aprovados enviados pelo Mentorship.",
)
install_error_handlers(app)

_ERRORS = {code: {"model": ErrorResponse} for code in (400, 401, 403, 404, 500, 503)}


@contextmanager
def optional_db() -> Iterator[psycopg.Connection | None]:
    """Conexão para cache e auditoria. Se o banco cair, o match segue sem eles."""
    try:
        conn = psycopg.connect(DATABASE_URL, connect_timeout=config.DATABASE_CONNECT_TIMEOUT)
    except psycopg.Error as exc:
        logger.warning("Banco indisponível; match sem cache e sem auditoria: %s", exc)
        yield None
        return
    try:
        try:
            register_vector(conn)
        except psycopg.Error as exc:
            logger.warning("pgvector indisponível: %s", exc)
            conn.rollback()
        yield conn
    finally:
        conn.close()


def _audit(conn: psycopg.Connection | None, **kwargs) -> None:
    if conn is None:
        return
    try:
        conn.commit()  # vetores novos do cache
        persist_audit(conn, **kwargs)
        conn.commit()
    except psycopg.Error:
        logger.exception("Falha ao gravar a auditoria do pedido %s", kwargs.get("request_id"))
        conn.rollback()


@app.get("/health")
def healthcheck():
    """Checa o banco (CR-15). Sem banco o match funciona, sem cache e sem auditoria."""
    database = "up"
    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=2) as conn:
            conn.execute("SELECT 1;")
    except Exception:  # noqa: BLE001
        database = "down"
    return {
        "status": "ok" if database == "up" else "degraded",
        "database": database,
        "version": SERVICE_VERSION,
        "algorithm_version": ALGORITHM_VERSION,
        "embedding_model": get_embedding_provider().model_name,
    }


@app.post(
    API_PREFIX,
    response_model=MatchmakingResponse,
    response_model_by_alias=True,
    responses=_ERRORS,
    summary="Melhor mentor entre os availableMentors",
)
def find_best_mentor(
    payload: MatchmakingRequest,
    response: Response,
    principal: Principal = Depends(require_roles(config.MATCHMAKING_ROLES)),
    correlation_header: str | None = Header(default=None, alias="X-Correlation-Id"),
) -> MatchmakingResponse:
    started = time.monotonic()
    request_id = uuid4()
    correlation_id = correlation_header or payload.mentorship_id
    headers = {"X-Match-Request-Id": str(request_id)}
    if correlation_id:
        headers["X-Correlation-Id"] = correlation_id

    def elapsed_ms() -> int:
        return int((time.monotonic() - started) * 1000)

    with optional_db() as conn:
        audit = dict(request_id=request_id, request=payload, correlation_id=correlation_id)
        try:
            outcome = rank_mentors(payload, conn=conn)
        except Exception as exc:  # noqa: BLE001 - modelo fora do ar, por exemplo
            logger.exception("Falha ao ranquear o pedido %s", request_id)
            if conn is not None:
                conn.rollback()
            _audit(conn, **audit, status="failed", outcome=None, chosen_mentor_id=None,
                   failure_reason=f"{type(exc).__name__}: {exc}"[:500], duration_ms=elapsed_ms())
            raise ApiError(503, "matchmaking_unavailable",
                           "Não foi possível calcular o match agora", headers)

        best = outcome.best
        if best is None or best.total_score < config.MATCH_MIN_SCORE:
            reason = "no_eligible_mentor" if best is None else "below_min_score"
            _audit(conn, **audit, status="no_match", outcome=outcome, chosen_mentor_id=None,
                   failure_reason=reason, duration_ms=elapsed_ms())
            message = (
                "Nenhum mentor elegível em availableMentors"
                if best is None
                else "Nenhum mentor atingiu o score mínimo"
            )
            raise ApiError(404, "no_eligible_mentor", message, headers)

        _audit(conn, **audit, status="completed", outcome=outcome, chosen_mentor_id=best.mentor_id,
               failure_reason=None, duration_ms=elapsed_ms())

    logger.info(
        "match %s mentee=%s mentor=%s score=%.4f candidatos=%d descartados=%d %dms",
        request_id, payload.mentee_id, best.mentor_id, best.total_score,
        len(outcome.ranked), len(outcome.discarded), elapsed_ms(),
    )
    response.headers.update(headers)
    return MatchmakingResponse(
        mentor_id=best.mentor_id,
        match_score=best.total_score,
        confidence=confidence_for(
            best.total_score, config.MATCH_CONFIDENCE_HIGH, config.MATCH_CONFIDENCE_MEDIUM
        ),
    )


# --- Auditoria (ROLE_ADMIN / ROLE_SERVICE) ------------------------------------------

_audit_auth = require_roles(config.AUDIT_ROLES)


def _require_db() -> psycopg.Connection:
    try:
        return psycopg.connect(DATABASE_URL, connect_timeout=config.DATABASE_CONNECT_TIMEOUT)
    except psycopg.Error:
        raise ApiError(503, "database_unavailable", "Banco de auditoria indisponível")


@app.get(f"{API_PREFIX}/requests/{{match_request_id}}", response_model=MatchRequestAudit, responses=_ERRORS)
def get_match_request(match_request_id: UUID, _: Principal = Depends(_audit_auth)) -> MatchRequestAudit:
    with _require_db() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, mentee_id, mentorship_id, correlation_id, status, chosen_mentor_id,
                   failure_reason, algorithm_version, duration_ms, created_at, result
            FROM match_requests WHERE id = %s;
            """,
            (match_request_id,),
        )
        row = cur.fetchone()
        if not row:
            raise ApiError(404, "not_found", "Pedido de match não encontrado")
        cur.execute(
            """
            SELECT mentor_id, reason, profile_status FROM match_discards
            WHERE match_request_id = %s ORDER BY created_at, mentor_id;
            """,
            (match_request_id,),
        )
        discards = [
            DiscardedCandidate(mentor_id=r[0], reason=r[1], profile_status=r[2]) for r in cur.fetchall()
        ]
    return MatchRequestAudit(
        match_request_id=row[0], mentee_id=row[1], mentorship_id=row[2], correlation_id=row[3],
        status=row[4], chosen_mentor_id=row[5], failure_reason=row[6], algorithm_version=row[7],
        duration_ms=row[8], created_at=row[9], ranking=row[10] or [], discards=discards,
    )


@app.get(
    f"{API_PREFIX}/decisions/{{mentor_id}}",
    response_model=list[MentorDecisionAudit],
    responses=_ERRORS,
)
def get_mentor_decisions(
    mentor_id: str, limit: int = 20, _: Principal = Depends(_audit_auth)
) -> list[MentorDecisionAudit]:
    limit = max(1, min(limit, 100))
    with _require_db() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, match_request_id, mentor_id, rank_position, total_score,
                   score_breakdown, weights, algorithm_version, created_at
            FROM match_decisions WHERE mentor_id = %s
            ORDER BY created_at DESC LIMIT %s;
            """,
            (mentor_id, limit),
        )
        rows = cur.fetchall()
    return [
        MentorDecisionAudit(
            decision_id=r[0], match_request_id=r[1], mentor_id=r[2], rank_position=r[3],
            total_score=float(r[4]), score_breakdown=r[5], weights=r[6], algorithm_version=r[7],
            created_at=r[8],
        )
        for r in rows
    ]


@app.get("/", include_in_schema=False)
def root() -> JSONResponse:
    return JSONResponse({"service": "matchmaking", "version": SERVICE_VERSION, "docs": "/docs"})
