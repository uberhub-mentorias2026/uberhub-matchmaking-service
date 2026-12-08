"""Scoring sobre os sinais que o Profile fornece: areas e miniBio.

Todos os sinais estão em escala absoluta [0, 1] (CR-07): o score de um mentor não
depende de quem mais está na lista. O RRF (posição nos rankings vetorial e lexical)
só desempata.
"""
import re
import unicodedata

from app.schemas import ScoreBreakdown, ScoreWeights

# Palavras sem conteúdo técnico, já sem acento.
STOPWORDS = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "da", "do", "das", "dos",
    "e", "ou", "em", "na", "no", "nas", "nos", "com", "sem", "para", "pra", "por",
    "pelo", "pela", "que", "se", "ao", "aos", "meu", "minha", "sobre", "como", "mais",
    "quero", "preciso", "ajuda", "busco", "aprender", "melhorar", "the", "and", "of",
    "to", "in", "for", "with",
}


def fold(text: str) -> str:
    """minúsculas, sem acento, separadores viram espaço ("Spring-Boot" -> "spring boot")."""
    no_accents = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9+#]+", " ", no_accents.lower()).strip()


def _stem(token: str) -> str:
    # Plural simples: "microsservicos" ~ "microsservico", "apis" ~ "api".
    return token[:-1] if len(token) > 3 and token.endswith("s") else token


def tokens(text: str) -> set[str]:
    return {_stem(t) for t in fold(text).split() if t not in STOPWORDS and len(t) >= 2}


def compute_skills_overlap(expertise: list[str], areas: list[str]) -> float | None:
    """Fração dos itens de expertise atendidos por alguma área do mentor.

    Um item é atendido quando todas as suas palavras aparecem numa mesma área:
    "Spring" casa com "Spring Boot"; "Java" não casa com "JavaScript".
    None quando o pedido não tem expertise (o sinal não se aplica).
    """
    wanted = [tokens(e) for e in expertise]
    wanted = [w for w in wanted if w]
    if not wanted:
        return None
    area_sets = [tokens(a) for a in areas]
    hits = sum(1 for w in wanted if any(w <= a for a in area_sets))
    return hits / len(wanted)


def compute_lexical_coverage(query_tokens: set[str], areas: list[str], mini_bio: str) -> float | None:
    """Fração das palavras da consulta presentes no mentor. Área vale 1; só na bio vale 0,6."""
    if not query_tokens:
        return None
    area_tokens = set().union(*(tokens(a) for a in areas)) if areas else set()
    bio_tokens = tokens(mini_bio)
    total = 0.0
    for t in query_tokens:
        if t in area_tokens:
            total += 1.0
        elif t in bio_tokens:
            total += 0.6
    return total / len(query_tokens)


def rescale_cosine(cosine_sim: float, floor: float = 0.0) -> float:
    """Leva o cosseno para [0, 1] em termos absolutos.

    Modelos como o e5 dão ~0.70 até para textos sem relação; o `floor` do provedor
    vira 0 e 1.0 continua 1.0.
    """
    floor = max(0.0, min(0.99, floor))
    return max(0.0, min(1.0, (float(cosine_sim) - floor) / (1.0 - floor)))


def rrf(ranks: list[int | None], k: int = 60) -> float:
    """Reciprocal Rank Fusion. Rank None = ausente daquele ranking."""
    return sum(1.0 / (k + r) for r in ranks if r is not None)


def calculate_score(
    *,
    skills: float | None,
    semantic: float | None,
    lexical: float | None,
    weights: ScoreWeights,
) -> float:
    """Média ponderada só dos sinais que se aplicam (None fica de fora e o peso também)."""
    pairs = [
        (skills, weights.skills_overlap),
        (semantic, weights.semantic_similarity),
        (lexical, weights.lexical_coverage),
    ]
    used = [(v, w) for v, w in pairs if v is not None and w > 0]
    total_weight = sum(w for _, w in used)
    if total_weight <= 0:
        return 0.0
    return round(max(0.0, min(1.0, sum(v * w for v, w in used) / total_weight)), 4)


def build_breakdown(
    skills: float | None, semantic: float | None, lexical: float | None, cosine_raw: float, rrf_score: float
) -> ScoreBreakdown:
    return ScoreBreakdown(
        skills_overlap=round(skills or 0.0, 4),
        semantic_similarity=round(semantic or 0.0, 4),
        lexical_coverage=round(lexical or 0.0, 4),
        cosine_raw=round(float(cosine_raw), 4),
        rrf=round(rrf_score, 6),
    )


def confidence_for(score: float, high: float, medium: float) -> str:
    if score >= high:
        return "high"
    if score >= medium:
        return "medium"
    return "low"
