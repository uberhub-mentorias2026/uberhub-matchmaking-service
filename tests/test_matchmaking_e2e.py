"""E2E com Postgres descartável: contrato do Mentorship, cache e auditoria."""
import psycopg
import pytest
from fastapi.testclient import TestClient

from tests.conftest import auth

pytestmark = pytest.mark.db

# Exatamente o JSON que o Jackson gera a partir de ExternalModels.MatchmakingRequest
# (MentorshipPreferences com Lombok, campos nulos incluídos).
MENTORSHIP_BODY = {
    "menteeId": "mentee-42",
    "preferences": {
        "expertise": ["Java", "Microsserviços"],
        "availableTimes": ["SEG_NOITE"],
        "preferredLanguage": None,
        "sessionFormat": "online",
    },
    "availableMentors": [
        {"mentorId": "mentor-demo-1", "miniBio": "Engenheira de software com foco em backend Java e carreira.",
         "areas": ["Java", "Spring Boot", "Carreira"], "schedulingLink": "https://calendar.google.com/mentor-demo-1",
         "status": "APPROVED"},
        {"mentorId": "mentor-demo-2", "miniBio": "Tech lead em dados e arquitetura de microsservicos.",
         "areas": ["Microsservicos", "Docker", "Banco de Dados"],
         "schedulingLink": "https://calendar.google.com/mentor-demo-2", "status": "APPROVED"},
        {"mentorId": "mentor-demo-3", "miniBio": "Product manager com experiencia em startups.",
         "areas": ["Produto", "Empreendedorismo"], "schedulingLink": "https://calendar.google.com/mentor-demo-3",
         "status": "APPROVED"},
        {"mentorId": "mentor-susp", "miniBio": "Java e microsserviços.", "areas": ["Java", "Microsservicos"],
         "schedulingLink": None, "status": "SUSPENDED"},
    ],
}


@pytest.fixture
def client(clean_db, monkeypatch):
    from app import main

    monkeypatch.setattr(main, "DATABASE_URL", clean_db)
    with TestClient(main.app) as c:
        yield c


def test_health_checks_database(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["database"] == "up"
    assert body["version"] == "0.6.0"


def test_mentorship_contract_and_audit_trail(client, clean_db):
    r = client.post("/api/v1/matchmaking", json=MENTORSHIP_BODY,
                    headers={**auth("ROLE_MENTEE", user_id="mentee-42"), "X-Correlation-Id": "corr-1"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"mentorId", "matchScore", "confidence"}
    assert body["mentorId"] in {"mentor-demo-1", "mentor-demo-2"}
    assert 0.0 <= body["matchScore"] <= 1.0
    assert body["confidence"] in {"high", "medium", "low"}
    assert r.headers["X-Correlation-Id"] == "corr-1"
    req_id = r.headers["X-Match-Request-Id"]

    admin = auth("ROLE_ADMIN")
    audit = client.get(f"/api/v1/matchmaking/requests/{req_id}", headers=admin).json()
    assert audit["status"] == "completed"
    assert audit["chosen_mentor_id"] == body["mentorId"]
    assert audit["correlation_id"] == "corr-1" and audit["mentee_id"] == "mentee-42"
    assert [d["reason"] for d in audit["discards"]] == ["not_approved"]
    assert audit["ranking"][0]["mentor_id"] == body["mentorId"]

    decisions = client.get(f"/api/v1/matchmaking/decisions/{body['mentorId']}", headers=auth("ROLE_SERVICE")).json()
    assert decisions[0]["rank_position"] == 1
    assert decisions[0]["weights"]["semantic_similarity"] == pytest.approx(0.45)


def test_embeddings_are_cached_by_text_hash(client, clean_db):
    from app.embedding_cache import clear_memory_cache

    first_resp = client.post("/api/v1/matchmaking", json=MENTORSHIP_BODY, headers=auth())
    assert first_resp.status_code == 200, first_resp.text
    with psycopg.connect(clean_db) as conn:
        first = conn.execute("SELECT count(*) FROM mentor_embeddings").fetchone()[0]
    assert first == 3  # só os elegíveis

    clear_memory_cache()  # força a leitura do banco
    second = client.post("/api/v1/matchmaking", json=MENTORSHIP_BODY, headers=auth())
    assert second.status_code == 200, second.text  # vetor lido do banco (pgvector Vector)
    assert second.json() == first_resp.json()
    with psycopg.connect(clean_db) as conn:
        assert conn.execute("SELECT count(*) FROM mentor_embeddings").fetchone()[0] == first


def test_no_eligible_mentor_is_404_and_audited(client, clean_db):
    body = {**MENTORSHIP_BODY, "availableMentors": [MENTORSHIP_BODY["availableMentors"][3]]}
    r = client.post("/api/v1/matchmaking", json=body, headers=auth())
    assert r.status_code == 404
    assert r.json()["error"] == "no_eligible_mentor"
    with psycopg.connect(clean_db) as conn:
        status, reason = conn.execute(
            "SELECT status, failure_reason FROM match_requests WHERE id = %s",
            (r.headers["X-Match-Request-Id"],),
        ).fetchone()
    assert (status, reason) == ("no_match", "no_eligible_mentor")


def test_model_failure_is_503_and_audited_as_failed(client, clean_db, monkeypatch):
    from app import matcher

    class Broken:
        model_name, dim, cosine_floor = "broken", 384, 0.0

        def embed_query(self, text):
            raise RuntimeError("modelo fora")

    monkeypatch.setattr(matcher, "get_embedding_provider", lambda: Broken())
    r = client.post("/api/v1/matchmaking", json=MENTORSHIP_BODY, headers=auth())
    assert r.status_code == 503 and r.json()["error"] == "matchmaking_unavailable"
    with psycopg.connect(clean_db) as conn:
        status, reason = conn.execute(
            "SELECT status, failure_reason FROM match_requests WHERE id = %s",
            (r.headers["X-Match-Request-Id"],),
        ).fetchone()
    assert status == "failed" and "modelo fora" in reason
