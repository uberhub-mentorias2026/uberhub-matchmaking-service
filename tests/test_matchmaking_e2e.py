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
