"""CR-13: JWT HS256 e formato de erro, sem banco."""
import pytest
from fastapi.testclient import TestClient

from app import main
from app.security import extract_roles
from tests.conftest import auth, make_token

BODY = {
    "menteeId": "mentee-1",
    "preferences": {"expertise": ["Java"], "availableTimes": [], "preferredLanguage": None,
                    "sessionFormat": None},
    "availableMentors": [
        {"mentorId": "mentor-1", "miniBio": "Backend Java.", "areas": ["Java"],
         "schedulingLink": "https://cal/1", "status": "APPROVED"},
    ],
}
ERROR_KEYS = {"status", "error", "message", "path", "timestamp"}


@pytest.fixture
def client(monkeypatch):
    # Banco inexistente: o match tem que funcionar sem cache e sem auditoria.
    monkeypatch.setattr(main, "DATABASE_URL", "postgresql://x:y@127.0.0.1:1/nada")
    with TestClient(main.app) as c:
        yield c


@pytest.mark.parametrize(
    "claim,expected",
    [
        ("ROLE_MENTEE,ROLE_MENTOR", {"ROLE_MENTEE", "ROLE_MENTOR"}),
        ("mentor admin", {"ROLE_MENTOR", "ROLE_ADMIN"}),
        (["Admin", "ROLE_SERVICE"], {"ROLE_ADMIN", "ROLE_SERVICE"}),
    ],
)
def test_roles_claim_is_parsed_like_mentorship(claim, expected):
    assert extract_roles({"roles": claim}) == expected
    assert extract_roles({"role": claim}) == expected


def test_missing_token_is_401_in_standard_format(client):
    r = client.post("/api/v1/matchmaking", json=BODY)
    assert r.status_code == 401
    body = r.json()
    assert set(body) == ERROR_KEYS
    assert body["error"] == "unauthorized" and body["path"] == "/api/v1/matchmaking"


def test_wrong_secret_and_expired_token_are_401(client):
    bad = {"Authorization": f"Bearer {make_token(secret='outro-segredo-com-mais-de-32-bytes!!')}"}
    assert client.post("/api/v1/matchmaking", json=BODY, headers=bad).status_code == 401
    expired = auth(expires_in=-3600)
    r = client.post("/api/v1/matchmaking", json=BODY, headers=expired)
    assert r.status_code == 401 and r.json()["message"] == "Token expirado"


def test_mentee_token_matches_without_database(client):
    r = client.post("/api/v1/matchmaking", json=BODY, headers=auth("ROLE_MENTEE"))
    assert r.status_code == 200, r.text
    assert set(r.json()) == {"mentorId", "matchScore", "confidence"}
    assert r.json()["mentorId"] == "mentor-1"
    assert r.headers["X-Match-Request-Id"]


def test_audit_endpoints_require_admin_or_service(client):
    r = client.get("/api/v1/matchmaking/decisions/mentor-1", headers=auth("ROLE_MENTEE"))
    assert r.status_code == 403 and r.json()["error"] == "forbidden"


def test_validation_error_is_400_with_field_names(client):
    r = client.post("/api/v1/matchmaking", json={"menteeId": "x"}, headers=auth())
    assert r.status_code == 400
    assert r.json()["error"] == "validation_error"
    assert "availableMentors" in r.json()["message"]


def test_old_async_routes_are_gone(client):
    assert client.post("/match-requests", json={}).status_code == 404
    assert client.post("/events/mentors", json={}).status_code == 404
    assert set(client.get("/match-requests/x").json()) == ERROR_KEYS


def test_health_reports_degraded_without_database(client):
    body = client.get("/health").json()
    assert body["status"] == "degraded" and body["database"] == "down"
