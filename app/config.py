"""Configuração única do serviço (CR-06, CR-07, CR-15).

Toda constante ajustável vem de variável de ambiente, com padrão aqui.
"""
import os

from app.schemas import ScoreWeights

# CR-15: uma só versão. FastAPI, README e algorithm_version derivam daqui.
SERVICE_VERSION = "0.5.0"
ALGORITHM_VERSION = f"v{SERVICE_VERSION}-e5-hybrid-rrf"

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://matchmaker:password@localhost:5433/matchmaking",
)

CANDIDATE_MARGIN_MULTIPLIER = int(os.getenv("CANDIDATE_MARGIN_MULTIPLIER", "4"))
RRF_K = int(os.getenv("RRF_K", "60"))

# CR-07: limiar da atenuação operacional. Medido sobre sinais absolutos
# (skills_overlap e cosseno reescalado), não sobre a posição no ranking.
# Calibre com: python -m eval.run_eval --sweep-threshold
OPERATIONAL_FIT_THRESHOLD = float(os.getenv("OPERATIONAL_FIT_THRESHOLD", "0.25"))
OPERATIONAL_ATTENUATION = float(os.getenv("OPERATIONAL_ATTENUATION", "0.35"))

ORIGIN_TIMEOUT_SECONDS = float(os.getenv("ORIGIN_TIMEOUT_SECONDS", "1.5"))
ORIGIN_MAX_RETRIES = int(os.getenv("ORIGIN_MAX_RETRIES", "2"))


def load_score_weights() -> ScoreWeights:
    """CR-06: os padrões ficam só em ScoreWeights; o ambiente sobrescreve campo a campo.

    Ex.: MATCH_WEIGHT_SEMANTIC_SIMILARITY=0.40
    """
    overrides: dict[str, float] = {}
    for field in ScoreWeights.model_fields:
        raw = os.getenv(f"MATCH_WEIGHT_{field.upper()}")
        if raw is not None and raw.strip():
            overrides[field] = float(raw)
    return ScoreWeights(**overrides)


SCORE_WEIGHTS = load_score_weights()
