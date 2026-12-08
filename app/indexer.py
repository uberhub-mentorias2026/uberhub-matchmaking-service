"""Indexador idempotente e versionado de eventos de mentor (CR-01, CR-08 no indexer).

Ordem do fluxo, numa única transação:
  1. Reserva o event_id (INSERT ... ON CONFLICT DO NOTHING). Duplicado sai aqui.
  2. Trava a linha do mentor e compara versões. Evento antigo sai aqui.
  3. Só então decide o vetor: recalcula apenas se o texto (hash) ou o modelo mudou.
  4. Upsert monotônico e grava o status final do evento.
"""
import psycopg
from pgvector.psycopg import register_vector

from app.config import DATABASE_URL
from app.embeddings import (
    EmbeddingProvider,
    get_embedding_provider,
    mentor_passage_text,
    text_hash,
)
from app.schemas import EventIngestionResult, MentorProfileEvent

UPSERT_SQL = """
    INSERT INTO mentors_index (
        mentor_id, name, bio, skills, language, format,
        experience_years, current_load, max_load,
        availability_slots, is_active, embedding, embedding_model, text_hash,
        search_tsv, version, updated_at
    )
    VALUES (
        %(mentor_id)s, %(name)s, %(bio)s, %(skills)s, %(language)s, %(format)s,
        %(experience_years)s, %(current_load)s, %(max_load)s,
        %(availability_slots)s, %(is_active)s, %(embedding)s, %(embedding_model)s, %(text_hash)s,
        setweight(to_tsvector('portuguese', %(fts_skills)s), 'A') ||
        setweight(to_tsvector('portuguese', %(fts_name)s), 'B') ||
        setweight(to_tsvector('portuguese', %(fts_bio)s), 'C'),
        %(version)s,
        NOW()
    )
    ON CONFLICT (mentor_id) DO UPDATE SET
        name = EXCLUDED.name,
        bio = EXCLUDED.bio,
        skills = EXCLUDED.skills,
        language = EXCLUDED.language,
        format = EXCLUDED.format,
        experience_years = EXCLUDED.experience_years,
        current_load = EXCLUDED.current_load,
        max_load = EXCLUDED.max_load,
        availability_slots = EXCLUDED.availability_slots,
        is_active = EXCLUDED.is_active,
        -- NULL = texto não mudou: mantém o vetor atual sem chamar o modelo.
        embedding = COALESCE(EXCLUDED.embedding, mentors_index.embedding),
        embedding_model = EXCLUDED.embedding_model,
        text_hash = EXCLUDED.text_hash,
        search_tsv = EXCLUDED.search_tsv,
        version = EXCLUDED.version,
        updated_at = NOW()
    WHERE EXCLUDED.version > mentors_index.version;
"""


def _result(event: MentorProfileEvent, status: str, recomputed: bool = False) -> EventIngestionResult:
    return EventIngestionResult(
        event_id=event.event_id,
        mentor_id=event.mentor_id,
        version=event.version,
        status=status,
        embedding_recomputed=recomputed,
    )


def upsert_mentor_event(
    event: MentorProfileEvent,
    provider: EmbeddingProvider | None = None,
    database_url: str | None = None,
) -> EventIngestionResult:
    provider = provider or get_embedding_provider()
    passage = mentor_passage_text(event.bio, event.skills)
    new_hash = text_hash(passage)

    with psycopg.connect(database_url or DATABASE_URL) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            # 1. Idempotência sem corrida: o UNIQUE decide, não um SELECT anterior.
            cur.execute(
                """
                INSERT INTO processed_events (event_id, mentor_id, event_version, status)
                VALUES (%s, %s, %s, 'processing')
                ON CONFLICT (event_id) DO NOTHING;
                """,
                (event.event_id, event.mentor_id, event.version),
            )
            if cur.rowcount == 0:
                conn.rollback()
                return _result(event, "duplicate_ignored")

            # 2. Versão: trava a linha para que dois eventos do mesmo mentor não se cruzem.
            cur.execute(
                """
                SELECT version, text_hash, embedding_model, embedding IS NOT NULL
                FROM mentors_index WHERE mentor_id = %s FOR UPDATE;
                """,
                (event.mentor_id,),
            )
            current = cur.fetchone()

            if current and current[0] >= event.version:
                status = "stale_version_ignored"
                recomputed = False
            else:
                # 3. Só recalcula o vetor se texto ou modelo mudaram.
                same_text = (
                    current is not None
                    and current[1] == new_hash
                    and current[2] == provider.model_name
                    and current[3]
                )
                embedding = None if same_text else provider.embed_passage(passage)
                recomputed = embedding is not None

                # 4. Upsert monotônico (a cláusula WHERE é a segunda linha de defesa).
                cur.execute(
                    UPSERT_SQL,
                    {
                        **event.model_dump(exclude={"event_id"}),
                        "embedding": embedding,
                        "embedding_model": provider.model_name,
                        "text_hash": new_hash,
                        "fts_skills": " ".join(event.skills),
                        "fts_name": event.name,
                        "fts_bio": event.bio,
                    },
                )
                status = "applied" if cur.rowcount > 0 else "stale_version_ignored"

            cur.execute(
                "UPDATE processed_events SET status = %s WHERE event_id = %s;",
                (status, event.event_id),
            )
        conn.commit()

    return _result(event, status, recomputed)
