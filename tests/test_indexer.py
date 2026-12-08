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
