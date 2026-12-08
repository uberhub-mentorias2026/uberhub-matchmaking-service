from contextlib import asynccontextmanager
from uuid import UUID, uuid4
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, status
from fastapi.responses import JSONResponse
import psycopg
from psycopg.types.json import Jsonb

from app.config import ALGORITHM_VERSION, DATABASE_URL, SERVICE_VERSION
from app.event_consumer import event_consumer
from app.indexer import upsert_mentor_event
from app.matcher import process_match_request
from app.schemas import (
    CandidateMatch,
    DiscardedCandidate,
    EventIngestionResult,
    MatchFeedbackCreate,
    MatchRequestAccepted,
    MatchRequestCreate,
    MatchResultResponse,
    MentorDecisionAudit,
    MentorProfileEvent,
    ScoreBreakdown,
    ScoreWeights,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await event_consumer.start()
    yield
    await event_consumer.stop()


app = FastAPI(title="Matchmaking Service", version=SERVICE_VERSION, lifespan=lifespan)


@app.get("/health")
def healthcheck():
    """CR-15: só responde ok se o banco responder."""
    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=2) as conn:
            conn.execute("SELECT 1;")
    except Exception as exc:  # noqa: BLE001 - qualquer falha de banco derruba o health
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "unavailable",
                "database": "down",
                "detail": type(exc).__name__,
                "version": SERVICE_VERSION,
            },
        )
    return {
        "status": "ok",
        "database": "up",
        "version": SERVICE_VERSION,
        "algorithm_version": ALGORITHM_VERSION,
    }


@app.post(
    "/events/mentors",
    response_model=EventIngestionResult,
    status_code=status.HTTP_200_OK,
)
def ingest_mentor_event(event: MentorProfileEvent) -> EventIngestionResult:
    return upsert_mentor_event(event)


@app.post(
    "/events/mentors/async",
    status_code=status.HTTP_202_ACCEPTED,
)
async def enqueue_mentor_event(event: MentorProfileEvent) -> dict[str, str]:
    await event_consumer.publish(event)
    return {"event_id": event.event_id, "status": "queued"}


@app.post(
    "/match-requests",
    response_model=MatchRequestAccepted,
    status_code=status.HTTP_202_ACCEPTED,
)
def create_match_request(
    payload: MatchRequestCreate,
    background_tasks: BackgroundTasks,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
) -> MatchRequestAccepted:
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            if idempotency_key:
                cur.execute(
                    "SELECT id, status FROM match_requests WHERE idempotency_key = %s;",
                    (idempotency_key,),
                )
                existing = cur.fetchone()
                if existing:
                    return MatchRequestAccepted(
                        match_request_id=existing[0],
                        status=existing[1],
                    )

            request_id = uuid4()
            cur.execute(
                """
                INSERT INTO match_requests (
                    id, idempotency_key, status, revalidation_status, payload, algorithm_version
                )
                VALUES (%s, %s, 'processing', 'pending', %s, %s);
                """,
                (
                    request_id,
                    idempotency_key,
                    Jsonb(payload.model_dump()),
                    ALGORITHM_VERSION,
                ),
            )
        conn.commit()

    background_tasks.add_task(process_match_request, request_id, payload)
    return MatchRequestAccepted(match_request_id=request_id, status="processing")


@app.get("/match-requests/{match_request_id}", response_model=MatchResultResponse)
def get_match_request(match_request_id: UUID) -> MatchResultResponse:
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, status, revalidation_status, algorithm_version, result, created_at
                FROM match_requests
                WHERE id = %s;
                """,
                (match_request_id,),
            )
            row = cur.fetchone()

    if not row:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Match request not found.",
        )

    raw_candidates = row[4] or []
    candidates = [CandidateMatch(**item) for item in raw_candidates]

    return MatchResultResponse(
        match_request_id=row[0],
        status=row[1],
        revalidation_status=row[2],
        algorithm_version=row[3],
        candidates=candidates,
        created_at=row[5],
    )


@app.post(
    "/match-requests/{match_request_id}/feedback",
    status_code=status.HTTP_201_CREATED,
)
def submit_match_feedback(
    match_request_id: UUID,
    feedback: MatchFeedbackCreate,
) -> dict[str, str]:
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT result FROM match_requests WHERE id = %s;",
                (match_request_id,),
            )
            row = cur.fetchone()
            if not row:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Match request not found.",
                )

            recommended_ids = {item["mentor_id"] for item in (row[0] or [])}
            if feedback.mentor_id not in recommended_ids:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Mentor was not recommended in this match request.",
                )

            feedback_id = uuid4()
            cur.execute(
                """
                INSERT INTO match_feedback (id, match_request_id, mentor_id, decision, reason)
                VALUES (%s, %s, %s, %s, %s);
                """,
                (
                    feedback_id,
                    match_request_id,
                    feedback.mentor_id,
                    feedback.decision,
                    feedback.reason,
                ),
            )
        conn.commit()

    return {
        "feedback_id": str(feedback_id),
        "match_request_id": str(match_request_id),
        "mentor_id": feedback.mentor_id,
        "decision": feedback.decision,
    }


@app.get("/decisions/{mentor_id}", response_model=list[MentorDecisionAudit])
def get_mentor_decisions(mentor_id: str, limit: int = 20) -> list[MentorDecisionAudit]:
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, match_request_id, mentor_id, rank_position,
                       total_score, score_breakdown, algorithm_version, created_at, weights
                FROM match_decisions
                WHERE mentor_id = %s
                ORDER BY created_at DESC
                LIMIT %s;
                """,
                (mentor_id, limit),
            )
            rows = cur.fetchall()

    return [
        MentorDecisionAudit(
            decision_id=row[0],
            match_request_id=row[1],
            mentor_id=row[2],
            rank_position=row[3],
            total_score=float(row[4]),
            score_breakdown=ScoreBreakdown(**row[5]),
            algorithm_version=row[6],
            created_at=row[7],
            weights=ScoreWeights(**row[8]) if row[8] else None,
        )
        for row in rows
    ]


@app.get(
    "/match-requests/{match_request_id}/discards",
    response_model=list[DiscardedCandidate],
)
def get_match_discards(match_request_id: UUID) -> list[DiscardedCandidate]:
    """CR-11: candidatos descartados na revalidação e o motivo."""
    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT mentor_id, reason, is_active, available_slots
                FROM match_discards
                WHERE match_request_id = %s
                ORDER BY created_at, mentor_id;
                """,
                (match_request_id,),
            )
            rows = cur.fetchall()
    return [
        DiscardedCandidate(mentor_id=r[0], reason=r[1], is_active=r[2], available_slots=r[3])
        for r in rows
    ]