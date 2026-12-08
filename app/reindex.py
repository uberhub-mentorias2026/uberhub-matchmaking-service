"""Recalcula vetores gerados por outro modelo (ex.: após migrar do hashing para o e5).

Uso: python -m app.reindex
Não mexe em version: o conteúdo do mentor não mudou, só o vetor.
"""
import psycopg
from pgvector.psycopg import register_vector

from app.config import DATABASE_URL
from app.embeddings import get_embedding_provider, mentor_passage_text, text_hash


def reindex(database_url: str | None = None) -> int:
    provider = get_embedding_provider()
    updated = 0
    with psycopg.connect(database_url or DATABASE_URL) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT mentor_id, bio, skills FROM mentors_index
                WHERE embedding IS NULL
                   OR embedding_model IS DISTINCT FROM %s
                FOR UPDATE;
                """,
                (provider.model_name,),
            )
            rows = cur.fetchall()
            for mentor_id, bio, skills in rows:
                passage = mentor_passage_text(bio, skills)
                cur.execute(
                    """
                    UPDATE mentors_index
                    SET embedding = %s, embedding_model = %s, text_hash = %s, updated_at = NOW()
                    WHERE mentor_id = %s;
                    """,
                    (provider.embed_passage(passage), provider.model_name, text_hash(passage), mentor_id),
                )
                updated += 1
        conn.commit()
    return updated


if __name__ == "__main__":
    print(f"Mentores reindexados: {reindex()}")
