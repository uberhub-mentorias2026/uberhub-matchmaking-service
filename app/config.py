"""Configuração única do serviço.

Toda constante ajustável vem de variável de ambiente, com padrão aqui.
"""
import logging
import os

from app.schemas import ScoreWeights

logger = logging.getLogger("matchmaking.config")

# Uma só versão. FastAPI, README, health e algorithm_version derivam daqui.
SERVICE_VERSION = "0.6.0"
ALGORITHM_VERSION = f"v{SERVICE_VERSION}-e5-hybrid"

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://matchmaker:password@localhost:5433/matchmaking",
)
# Timeout curto: o banco só guarda cache e auditoria. Se cair, o match segue sem eles.
DATABASE_CONNECT_TIMEOUT = int(os.getenv("DATABASE_CONNECT_TIMEOUT", "2"))

RRF_K = int(os.getenv("RRF_K", "60"))

# Confiança derivada do matchScore (escala absoluta 0..1).
# Calibre com: python -m eval.run_eval  (mostra o score do 1º colocado de cada caso)
MATCH_CONFIDENCE_HIGH = float(os.getenv("MATCH_CONFIDENCE_HIGH", "0.60"))
MATCH_CONFIDENCE_MEDIUM = float(os.getenv("MATCH_CONFIDENCE_MEDIUM", "0.35"))
# Abaixo disso não há match (404 no_eligible_mentor). 0 = sempre devolve o melhor.
MATCH_MIN_SCORE = float(os.getenv("MATCH_MIN_SCORE", "0.0"))
# Quantos colocados vão para a auditoria (match_decisions). A resposta usa só o 1º.
AUDIT_TOP_N = int(os.getenv("AUDIT_TOP_N", "3"))

# Status do Profile aceitos como elegíveis. Mentor sem status conta como aprovado,
# porque a lista vem do endpoint de aprovados do Profile.
ACCEPTED_MENTOR_STATUSES = {
    s.strip().upper()
    for s in os.getenv("ACCEPTED_MENTOR_STATUSES", "APPROVED").split(",")
    if s.strip()
}

# Carrega o modelo na subida: o RestClient do Mentorship não tem timeout,
# e a primeira chamada não deve esperar a carga do e5.
EMBEDDING_WARMUP = os.getenv("EMBEDDING_WARMUP", "true").lower() == "true"

# --- JWT (CR-13) -------------------------------------------------------------
# Mesmo segredo do auth-service e do Mentorship. O padrão é o de dev do Mentorship.
DEV_JWT_SECRET = "dev-only-secret-change-me-0123456789-abcdef"
JWT_SECRET = os.getenv("JWT_SECRET", DEV_JWT_SECRET)
JWT_ALGORITHMS = [a.strip() for a in os.getenv("JWT_ALGORITHMS", "HS256").split(",") if a.strip()]
JWT_ROLES_CLAIM = [c.strip() for c in os.getenv("JWT_ROLES_CLAIM", "roles,role").split(",") if c.strip()]
JWT_LEEWAY_SECONDS = int(os.getenv("JWT_LEEWAY_SECONDS", "30"))
# Vazio = qualquer token válido. O Mentorship repassa o token do mentorado (ROLE_MENTEE).
MATCHMAKING_ROLES = {
    r.strip().upper() for r in os.getenv("MATCHMAKING_ROLES", "").split(",") if r.strip()
}
# Endpoints de auditoria: só admin ou serviço.
AUDIT_ROLES = {
    r.strip().upper()
    for r in os.getenv("AUDIT_ROLES", "ROLE_ADMIN,ROLE_SERVICE").split(",")
    if r.strip()
}

if JWT_SECRET == DEV_JWT_SECRET:
    logger.warning("JWT_SECRET não definido: usando o segredo de desenvolvimento.")


def load_score_weights() -> ScoreWeights:
    """Os padrões ficam só em ScoreWeights; o ambiente sobrescreve campo a campo.

    Ex.: MATCH_WEIGHT_SEMANTIC_SIMILARITY=0.50
    """
    overrides: dict[str, float] = {}
    for field in ScoreWeights.model_fields:
        raw = os.getenv(f"MATCH_WEIGHT_{field.upper()}")
        if raw is not None and raw.strip():
            overrides[field] = float(raw)
    return ScoreWeights(**overrides)


SCORE_WEIGHTS = load_score_weights()
