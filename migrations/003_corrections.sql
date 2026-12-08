-- 003: correções CR-01, CR-05, CR-06 e CR-11.

-- CR-01: rastrear qual modelo gerou o vetor e o hash do texto embutido.
ALTER TABLE mentors_index
    ADD COLUMN IF NOT EXISTS embedding_model VARCHAR(128),
    ADD COLUMN IF NOT EXISTS text_hash CHAR(64);

-- Vetores antigos vieram do hashing (sem modelo): ficam marcados para reindexação
-- (python -m app.reindex recalcula todos cujo embedding_model difere do atual).
UPDATE mentors_index SET embedding_model = 'legacy-hashing' WHERE embedding_model IS NULL;

-- CR-06: pesos usados em cada decisão.
ALTER TABLE match_decisions ADD COLUMN IF NOT EXISTS weights JSONB;

-- CR-05: renomeia a chave goal_alignment -> availability_fit nas decisões antigas.
UPDATE match_decisions
SET score_breakdown = (score_breakdown - 'goal_alignment')
    || jsonb_build_object('availability_fit', score_breakdown -> 'goal_alignment')
WHERE score_breakdown ? 'goal_alignment';

-- CR-11: candidatos descartados na revalidação, com o motivo.
CREATE TABLE IF NOT EXISTS match_discards (
    id UUID PRIMARY KEY,
    match_request_id UUID NOT NULL REFERENCES match_requests(id) ON DELETE CASCADE,
    mentor_id VARCHAR(64) NOT NULL,
    reason VARCHAR(32) NOT NULL
        CHECK (reason IN ('inactive', 'no_slots', 'missing_in_origin')),
    is_active BOOLEAN,
    available_slots INT,
    revalidation_status VARCHAR(32) NOT NULL,
    algorithm_version VARCHAR(32) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_discards_mentor
    ON match_discards (mentor_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_discards_request
    ON match_discards (match_request_id);
