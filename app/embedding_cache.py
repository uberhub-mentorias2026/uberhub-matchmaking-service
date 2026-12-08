"""Cache de vetores dos mentores por hash do texto (miniBio + areas).

Dois níveis: memória do processo (LRU) e a tabela mentor_embeddings. O vetor só é
calculado quando o texto muda ou o modelo muda. Se o banco estiver fora, o cache em
memória e o modelo bastam: o match não depende do banco.
"""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict

import psycopg

from app.embeddings import EmbeddingProvider, text_hash

logger = logging.getLogger("matchmaking.embedding_cache")

_MEMORY_MAX = 5000
_memory: "OrderedDict[tuple[str, str], list[float]]" = OrderedDict()
_lock = threading.Lock()


def _mem_get(key: tuple[str, str]) -> list[float] | None:
    with _lock:
        vec = _memory.get(key)
        if vec is not None:
            _memory.move_to_end(key)
        return vec


def _mem_put(key: tuple[str, str], vec: list[float]) -> None:
    with _lock:
        _memory[key] = vec
        _memory.move_to_end(key)
        while len(_memory) > _MEMORY_MAX:
            _memory.popitem(last=False)


def _to_list(emb) -> list[float]:
    """pgvector >= 0.3 devolve `Vector` (não iterável); versões antigas, ndarray ou lista."""
    if hasattr(emb, "to_list"):
        return [float(x) for x in emb.to_list()]
    return [float(x) for x in emb]


def clear_memory_cache() -> None:
    with _lock:
        _memory.clear()


def get_passage_vectors(
    texts: list[str],
    provider: EmbeddingProvider,
    conn: psycopg.Connection | None = None,
) -> tuple[list[list[float]], int]:
    """Devolve os vetores na ordem de `texts` e quantos foram calculados agora."""
    model = provider.model_name
    hashes = [text_hash(t) for t in texts]
    found: dict[str, list[float]] = {}

    for h in set(hashes):
        vec = _mem_get((model, h))
        if vec is not None:
            found[h] = vec

    missing = [h for h in set(hashes) if h not in found]
    if missing and conn is not None:
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT text_hash, embedding FROM mentor_embeddings
                    WHERE embedding_model = %s AND text_hash = ANY(%s);
                    """,
                    (model, missing),
                )
                for h, emb in cur.fetchall():
                    vec = _to_list(emb)
                    found[h] = vec
                    _mem_put((model, h), vec)
        except psycopg.Error as exc:
            logger.warning("Cache de embeddings no banco indisponível: %s", exc)
            conn = None

    to_compute: dict[str, str] = {}
    for t, h in zip(texts, hashes):
        if h not in found and h not in to_compute:
            to_compute[h] = t

    if to_compute:
        new_vecs = provider.embed_passages(list(to_compute.values()))
        for h, vec in zip(to_compute.keys(), new_vecs):
            found[h] = vec
            _mem_put((model, h), vec)
        if conn is not None:
            try:
                with conn.cursor() as cur:
                    cur.executemany(
                        """
                        INSERT INTO mentor_embeddings (text_hash, embedding_model, embedding)
                        VALUES (%s, %s, %s)
                        ON CONFLICT (text_hash, embedding_model) DO NOTHING;
                        """,
                        [(h, model, found[h]) for h in to_compute],
                    )
            except psycopg.Error as exc:
                logger.warning("Não gravou embeddings no cache do banco: %s", exc)

    return [found[h] for h in hashes], len(to_compute)
