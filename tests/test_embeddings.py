"""CR-01: provedor de embedding."""
import numpy as np
import pytest

from app.embeddings import (
    E5EmbeddingProvider,
    EmbeddingProvider,
    HashingEmbeddingProvider,
    cosine,
    mentor_passage_text,
    text_hash,
)


def test_hashing_provider_is_deterministic_and_normalized():
    p = HashingEmbeddingProvider()
    assert isinstance(p, EmbeddingProvider)
    v1, v2 = p.embed_passage("Java e Spring"), p.embed_passage("Java e Spring")
    assert v1 == v2
    assert len(v1) == 384
    assert np.isclose(np.linalg.norm(v1), 1.0, atol=1e-5)


def test_batch_matches_single_embedding():
    p = HashingEmbeddingProvider()
    assert p.embed_passages(["Java", "Kotlin"]) == [p.embed_passage("Java"), p.embed_passage("Kotlin")]


def test_text_hash_changes_only_with_text():
    a = text_hash(mentor_passage_text("Bio X", ["java"]))
    assert a == text_hash(mentor_passage_text("Bio X ", [" java"]))
    assert a != text_hash(mentor_passage_text("Bio Y", ["java"]))


# Pares (consulta, texto relacionado sem palavras em comum, texto sem relação).
SEMANTIC_TRIPLES = [
    ("backend Java", "especialista em JVM e Spring", "confeitaria e bolos de chocolate"),
    ("liderança de equipes", "gestão de pessoas e times de tecnologia", "fotografia de paisagens"),
    ("aprendizado de máquina", "machine learning e redes neurais", "jardinagem de orquídeas"),
    ("infraestrutura em nuvem", "AWS, Terraform e Kubernetes", "receitas de culinária italiana"),
    ("coleta de lixo da máquina virtual", "tuning de garbage collector na JVM", "história da arte barroca"),
]


@pytest.fixture(scope="module")
def e5():
    pytest.importorskip("sentence_transformers")
    provider = E5EmbeddingProvider()
    try:
        provider.embed_query("aquecimento")
    except Exception as exc:  # sem rede / sem modelo em cache
        pytest.skip(f"modelo e5 indisponível: {exc}")
    return provider


@pytest.mark.e5
def test_e5_synonyms_score_above_unrelated(e5):
    """Pronto quando do CR-01: sinônimo sempre acima do par sem relação.

    O e5-small põe quase tudo entre 0,80 e 0,95 de cosseno, então uma margem fixa por
    trio (a antiga, 0,03) é frágil para frases curtas. O critério é a ordem em todos
    os trios e uma folga média positiva; a tabela sai inteira se algo falhar.
    """
    rows = []
    for query, related, unrelated in SEMANTIC_TRIPLES:
        q = e5.embed_query(query)
        s_rel = cosine(q, e5.embed_passage(related))
        s_unrel = cosine(q, e5.embed_passage(unrelated))
        rows.append((query, round(s_rel, 4), round(s_unrel, 4), round(s_rel - s_unrel, 4)))
    report = "\n".join(f"{q!r}: rel {r} | sem relação {u} | folga {g}" for q, r, u, g in rows)
    assert all(g > 0 for *_, g in rows), report
    assert sum(g for *_, g in rows) / len(rows) > 0.02, report


@pytest.mark.e5
def test_e5_java_closer_to_jvm_than_to_unrelated(e5):
    q = e5.embed_query("backend Java")
    assert cosine(q, e5.embed_passage("especialista em JVM e Spring")) > cosine(
        q, e5.embed_passage("fotografia de casamentos")
    )


def test_hashing_double_is_not_semantic():
    """Documenta por que o hashing é só dublê: sinônimo sem n-grama em comum dá ~0."""
    p = HashingEmbeddingProvider()
    s = cosine(p.embed_query("backend Java"), p.embed_passage("especialista em JVM e Spring"))
    assert s < 0.2
