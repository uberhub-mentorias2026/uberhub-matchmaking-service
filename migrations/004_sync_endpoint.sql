-- 004: endpoint síncrono POST /api/v1/matchmaking (contrato do Mentorship).
-- O índice por eventos, a fila e a revalidação na origem saíram do serviço.

-- Cache de vetores por hash do texto do mentor (miniBio + areas).
CREATE TABLE IF NOT EXISTS mentor_embeddings (
    text_hash CHAR(64) NOT NULL,
    embedding_model VARCHAR(128) NOT NULL,
    embedding vector(384) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (text_hash, embedding_model)
);

-- Fluxo antigo: índice alimentado por eventos e feedback do /match-requests.
DROP TABLE IF EXISTS match_feedback;
DROP TABLE IF EXISTS processed_events;
DROP TABLE IF EXISTS mentors_index;

-- match_requests vira o registro de cada chamada síncrona (CR-09, CR-12).
ALTER TABLE match_requests
    ADD COLUMN IF NOT EXISTS mentee_id VARCHAR(128),
    ADD COLUMN IF NOT EXISTS mentorship_id VARCHAR(128),
    ADD COLUMN IF NOT EXISTS correlation_id VARCHAR(128),
    ADD COLUMN IF NOT EXISTS chosen_mentor_id VARCHAR(128),
    ADD COLUMN IF NOT EXISTS failure_reason TEXT,
    ADD COLUMN IF NOT EXISTS duration_ms INT;
ALTER TABLE match_requests DROP COLUMN IF EXISTS idempotency_key;
ALTER TABLE match_requests ALTER COLUMN revalidation_status DROP NOT NULL;
ALTER TABLE match_requests ALTER COLUMN revalidation_status DROP DEFAULT;
ALTER TABLE match_requests ALTER COLUMN algorithm_version TYPE VARCHAR(64);
CREATE INDEX IF NOT EXISTS idx_requests_mentee ON match_requests (mentee_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_requests_correlation ON match_requests (correlation_id);

ALTER TABLE match_decisions ALTER COLUMN algorithm_version TYPE VARCHAR(64);
ALTER TABLE match_decisions ALTER COLUMN mentor_id TYPE VARCHAR(128);

-- CR-11: novos motivos de descarte. Os antigos continuam válidos para o histórico.
ALTER TABLE match_discards DROP CONSTRAINT IF EXISTS match_discards_reason_check;
ALTER TABLE match_discards
    ADD CONSTRAINT match_discards_reason_check CHECK (reason IN (
        'not_approved', 'self_match', 'duplicate', 'excluded', 'invalid',
        'inactive', 'no_slots', 'missing_in_origin'
    ));
ALTER TABLE match_discards ADD COLUMN IF NOT EXISTS profile_status VARCHAR(32);
ALTER TABLE match_discards ALTER COLUMN mentor_id DROP NOT NULL;
ALTER TABLE match_discards ALTER COLUMN mentor_id TYPE VARCHAR(128);
ALTER TABLE match_discards ALTER COLUMN revalidation_status DROP NOT NULL;
ALTER TABLE match_discards ALTER COLUMN algorithm_version TYPE VARCHAR(64);
