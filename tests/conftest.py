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
os.environ.setdefault("JWT_SECRET", "segredo-de-teste-com-pelo-menos-32-bytes!!")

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
        try:  # testcontainers 4.x novo
            from testcontainers.community.postgres import PostgresContainer
        except ImportError:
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

    from app.embedding_cache import clear_memory_cache

    clear_memory_cache()
    with psycopg.connect(db_url, autocommit=True) as conn:
        conn.execute(
            "TRUNCATE mentor_embeddings, match_requests, match_decisions, match_discards CASCADE;"
        )
    return db_url


def make_token(roles="ROLE_MENTEE", user_id="mentee-1", expires_in=300, secret=None, **extra):
    """JWT HS256 igual ao do auth-service: sub = e-mail, userId, roles em texto."""
    import time

    import jwt

    now = int(time.time())
    claims = {"sub": f"{user_id}@uberhub.dev", "userId": user_id, "roles": roles,
              "iat": now, "exp": now + expires_in, **extra}
    return jwt.encode(claims, secret or os.environ["JWT_SECRET"], algorithm="HS256")


def auth(roles="ROLE_MENTEE", **kw) -> dict[str, str]:
    return {"Authorization": f"Bearer {make_token(roles, **kw)}"}
