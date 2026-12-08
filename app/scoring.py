from app.config import OPERATIONAL_ATTENUATION, OPERATIONAL_FIT_THRESHOLD
from app.schemas import ScoreBreakdown, ScoreWeights


def _normalize_tokens(items: list[str]) -> set[str]:
    return {item.strip().lower() for item in items if item.strip()}


def compute_skills_overlap(requested_tags: list[str], mentor_skills: list[str]) -> float:
    req = _normalize_tokens(requested_tags)
    if not req:
        return 1.0
    skills = _normalize_tokens(mentor_skills)
    return len(req & skills) / len(req)


def rescale_cosine(cosine_sim: float, floor: float = 0.0) -> float:
    """Leva o cosseno para [0, 1] em termos absolutos (CR-07).

    Modelos como o e5 dão ~0.70 até para textos sem relação; o `floor` do provedor
    vira 0 e 1.0 continua 1.0.
    """
    floor = max(0.0, min(0.99, floor))
    return max(0.0, min(1.0, (float(cosine_sim) - floor) / (1.0 - floor)))


def compute_hybrid_relevance(
    cosine_sim: float, rrf_raw: float, rrf_k: int = 60, cosine_floor: float = 0.0
) -> float:
    max_rrf = 2.0 / (rrf_k + 1)
    norm_rrf = max(0.0, min(1.0, float(rrf_raw) / max_rrf))
    return (0.55 * rescale_cosine(cosine_sim, cosine_floor)) + (0.45 * norm_rrf)


def compute_seniority_fit(experience_years: int, min_experience_years: int) -> float:
    if min_experience_years <= 0:
        return min(1.0, experience_years / 10.0)
    if experience_years < min_experience_years:
        return max(0.0, experience_years / min_experience_years)
    bonus = min(1.0, (experience_years - min_experience_years) / 5.0)
    return 0.70 + (0.30 * bonus)


def compute_mentor_load(available_slots: int, max_load: int) -> float:
    capacity = max(1, max_load)
    return max(0.0, min(1.0, available_slots / capacity))


def compute_availability_fit(
    requested_slots: list[str],
    mentor_slots: list[str],
    requested_format: str,
    mentor_format: str,
) -> float:
    """CR-05: antigo goal_alignment. Mede encaixe de horário (80%) e formato (20%)."""
    req = _normalize_tokens(requested_slots)
    if not req:
        slot_score = 1.0
    else:
        avail = _normalize_tokens(mentor_slots)
        slot_score = len(req & avail) / len(req)

    format_score = 1.0 if mentor_format == requested_format else 0.85
    return (0.80 * slot_score) + (0.20 * format_score)


def compute_technical_fit(
    requested_tags: list[str], skills_score: float, cosine_sim: float, cosine_floor: float
) -> float:
    """Aderência técnica em escala absoluta, usada só para decidir a atenuação (CR-07).

    Sem tags no pedido, skills_overlap vale 1.0 por definição e não informa nada;
    nesse caso conta só a similaridade semântica.
    """
    semantic = rescale_cosine(cosine_sim, cosine_floor)
    if not _normalize_tokens(requested_tags):
        return semantic
    return (skills_score + semantic) / 2.0


def calculate_candidate_score(
    *,
    requested_tags: list[str],
    mentor_skills: list[str],
    cosine_sim: float,
    rrf_raw: float,
    experience_years: int,
    min_experience_years: int,
    available_slots: int,
    max_load: int,
    requested_slots: list[str],
    mentor_slots: list[str],
    requested_format: str,
    mentor_format: str,
    weights: ScoreWeights,
    cosine_floor: float = 0.0,
    rrf_k: int = 60,
    fit_threshold: float | None = None,
    attenuation: float | None = None,
) -> tuple[float, ScoreBreakdown]:
    threshold = OPERATIONAL_FIT_THRESHOLD if fit_threshold is None else fit_threshold
    factor = OPERATIONAL_ATTENUATION if attenuation is None else attenuation

    skills_score = compute_skills_overlap(requested_tags, mentor_skills)
    hybrid_score = compute_hybrid_relevance(cosine_sim, rrf_raw, rrf_k, cosine_floor)
    seniority_score = compute_seniority_fit(experience_years, min_experience_years)
    load_score = compute_mentor_load(available_slots, max_load)
    availability_score = compute_availability_fit(
        requested_slots, mentor_slots, requested_format, mentor_format
    )

    breakdown = ScoreBreakdown(
        skills_overlap=round(skills_score, 4),
        semantic_similarity=round(hybrid_score, 4),
        seniority_fit=round(seniority_score, 4),
        mentor_load=round(load_score, 4),
        availability_fit=round(availability_score, 4),
    )

    w = weights
    total_weight = (
        w.skills_overlap + w.semantic_similarity + w.seniority_fit + w.mentor_load + w.availability_fit
    ) or 1.0

    technical_fit = compute_technical_fit(requested_tags, skills_score, cosine_sim, cosine_floor)
    operational_multiplier = 1.0 if technical_fit >= threshold else factor

    weighted_sum = (
        breakdown.skills_overlap * w.skills_overlap
        + breakdown.semantic_similarity * w.semantic_similarity
        + (
            breakdown.seniority_fit * w.seniority_fit
            + breakdown.mentor_load * w.mentor_load
            + breakdown.availability_fit * w.availability_fit
        )
        * operational_multiplier
    ) / total_weight

    return round(max(0.0, min(1.0, weighted_sum)), 4), breakdown
