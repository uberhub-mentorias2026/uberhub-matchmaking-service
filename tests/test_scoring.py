"""CR-05, CR-06, CR-07: scoring."""
import pytest

from app import config
from app.schemas import ScoreBreakdown, ScoreWeights
from app.scoring import (
    calculate_candidate_score,
    compute_availability_fit,
    compute_hybrid_relevance,
    compute_skills_overlap,
    compute_technical_fit,
    rescale_cosine,
)


def _score(**kw):
    base = dict(
        requested_tags=["java"],
        mentor_skills=["java"],
        cosine_sim=0.9,
        rrf_raw=2 / 61,
        experience_years=8,
        min_experience_years=5,
        available_slots=2,
        max_load=3,
        requested_slots=["SEG_NOITE"],
        mentor_slots=["SEG_NOITE"],
        requested_format="online",
        mentor_format="online",
        weights=ScoreWeights(),
        fit_threshold=0.25,
        attenuation=0.35,
    )
    base.update(kw)
    return calculate_candidate_score(**base)


def test_skills_overlap():
    assert compute_skills_overlap(["Java", "Kafka"], ["java"]) == 0.5
    assert compute_skills_overlap([], ["java"]) == 1.0


def test_rescale_cosine_is_absolute():
    assert rescale_cosine(0.70, floor=0.70) == 0.0
    assert rescale_cosine(1.0, floor=0.70) == 1.0
    assert rescale_cosine(0.85, floor=0.70) == pytest.approx(0.5)
    assert rescale_cosine(-0.2, floor=0.0) == 0.0


def test_hybrid_relevance_max_is_one():
    assert compute_hybrid_relevance(1.0, 2 / 61, 60) == pytest.approx(1.0)


def test_availability_fit_replaces_goal_alignment():
    assert compute_availability_fit(["SEG_NOITE"], ["SEG_NOITE"], "online", "online") == 1.0
    assert compute_availability_fit(["SEG_NOITE"], [], "online", "hibrido") == pytest.approx(0.17)
    _, breakdown = _score()
    assert "availability_fit" in breakdown.model_dump()
    assert "goal_alignment" not in breakdown.model_dump()


def test_breakdown_reads_legacy_goal_alignment_key():
    legacy = {"skills_overlap": 1, "semantic_similarity": 1, "seniority_fit": 1,
              "mentor_load": 1, "goal_alignment": 0.4}
    assert ScoreBreakdown(**legacy).availability_fit == 0.4


def test_technical_fit_without_tags_uses_only_semantics():
    assert compute_technical_fit([], 1.0, 0.70, 0.70) == 0.0
    assert compute_technical_fit(["java"], 1.0, 0.70, 0.70) == 0.5


def test_attenuation_applies_below_threshold_only():
    strong, _ = _score()
    weak, _ = _score(requested_tags=["rust"], cosine_sim=0.1)
    weak_no_att, _ = _score(requested_tags=["rust"], cosine_sim=0.1, fit_threshold=0.0)
    assert strong > weak
    assert weak < weak_no_att  # a atenuação derrubou os critérios operacionais


def test_rrf_position_does_not_trigger_attenuation():
    """CR-07: candidato tecnicamente forte não é atenuado só por estar mal no ranking RRF."""
    first, _ = _score(rrf_raw=2 / 61)
    last, _ = _score(rrf_raw=1 / 100)
    _, bd = _score(rrf_raw=1 / 100)
    op = (bd.seniority_fit * 0.15 + bd.mentor_load * 0.10 + bd.availability_fit * 0.10)
    sem = bd.skills_overlap * 0.30 + bd.semantic_similarity * 0.35
    assert last == pytest.approx(round(sem + op, 4), abs=1e-4)
    assert first > last


def test_weights_single_source_and_env_override(monkeypatch):
    assert config.load_score_weights() == ScoreWeights()
    monkeypatch.setenv("MATCH_WEIGHT_SEMANTIC_SIMILARITY", "0.5")
    monkeypatch.setenv("MATCH_WEIGHT_AVAILABILITY_FIT", "0")
    w = config.load_score_weights()
    assert w.semantic_similarity == 0.5 and w.availability_fit == 0.0


def test_weights_reject_all_zero():
    with pytest.raises(ValueError):
        ScoreWeights(skills_overlap=0, semantic_similarity=0, seniority_fit=0,
                     mentor_load=0, availability_fit=0)


def test_score_in_unit_interval():
    total, _ = _score()
    assert 0.0 <= total <= 1.0
