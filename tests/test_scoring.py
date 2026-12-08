"""Scoring sobre areas e miniBio: sinais absolutos, pesos de uma fonte só."""
import pytest

from app import config
from app.schemas import ScoreWeights
from app.scoring import (
    calculate_score,
    compute_lexical_coverage,
    compute_skills_overlap,
    confidence_for,
    fold,
    rescale_cosine,
    rrf,
    tokens,
)


def test_fold_removes_accents_case_and_separators():
    assert fold("Microsserviços / Spring-Boot") == "microsservicos spring boot"
    assert tokens("Gestão de Pessoas") == {"gestao", "pessoa"}


def test_skills_overlap_java_is_not_javascript():
    assert compute_skills_overlap(["Java"], ["JavaScript", "Node.js"]) == 0.0
    assert compute_skills_overlap(["Java"], ["Java", "Spring Boot"]) == 1.0


def test_skills_overlap_partial_item_and_accents():
    # "Spring" está contido em "Spring Boot"; "microsserviços" casa com "Microsservicos".
    assert compute_skills_overlap(["spring", "microsserviços"], ["Spring Boot", "Microsservicos"]) == 1.0
    assert compute_skills_overlap(["Java", "Kafka"], ["Java"]) == 0.5


def test_skills_overlap_without_expertise_is_not_applicable():
    assert compute_skills_overlap([], ["Java"]) is None


def test_lexical_coverage_weights_area_over_bio():
    q = tokens("kafka java")
    assert compute_lexical_coverage(q, ["Kafka", "Java"], "") == 1.0
    assert compute_lexical_coverage(q, [], "Trabalho com Kafka e Java") == pytest.approx(0.6)
    assert compute_lexical_coverage(set(), ["Java"], "x") is None


def test_rescale_cosine_uses_absolute_floor():
    assert rescale_cosine(0.70, 0.70) == 0.0
    assert rescale_cosine(1.0, 0.70) == 1.0
    assert rescale_cosine(0.85, 0.70) == pytest.approx(0.5)


def test_rrf_ignores_missing_rank():
    assert rrf([1, None], 60) == pytest.approx(1 / 61)
    assert rrf([1, 1], 60) == pytest.approx(2 / 61)


def test_score_ignores_signals_that_do_not_apply():
    w = ScoreWeights(skills_overlap=0.35, semantic_similarity=0.45, lexical_coverage=0.20)
    full = calculate_score(skills=1.0, semantic=1.0, lexical=1.0, weights=w)
    assert full == 1.0
    # Sem expertise, só semântica e lexical contam, e o peso das skills some do denominador.
    only_sem = calculate_score(skills=None, semantic=0.5, lexical=None, weights=w)
    assert only_sem == 0.5
    assert calculate_score(skills=None, semantic=None, lexical=None, weights=w) == 0.0


def test_score_is_absolute_not_relative():
    w = ScoreWeights()
    a = calculate_score(skills=0.0, semantic=0.1, lexical=0.0, weights=w)
    assert a < 0.1  # um mentor ruim continua com score baixo mesmo sendo o 1º da lista


def test_confidence_thresholds():
    assert confidence_for(0.8, 0.6, 0.35) == "high"
    assert confidence_for(0.4, 0.6, 0.35) == "medium"
    assert confidence_for(0.1, 0.6, 0.35) == "low"


def test_weights_have_single_source_and_env_override(monkeypatch):
    assert config.load_score_weights() == ScoreWeights()
    monkeypatch.setenv("MATCH_WEIGHT_SEMANTIC_SIMILARITY", "0.9")
    assert config.load_score_weights().semantic_similarity == 0.9


def test_weights_must_sum_positive():
    with pytest.raises(ValueError):
        ScoreWeights(skills_overlap=0, semantic_similarity=0, lexical_coverage=0)
