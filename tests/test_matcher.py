"""Ranking sobre availableMentors, sem banco (dublê de hashing)."""
from app.embeddings import HashingEmbeddingProvider
from app.matcher import filter_mentors, rank_mentors
from app.schemas import MatchmakingRequest

PROVIDER = HashingEmbeddingProvider()

MENTORS = [
    {"mentorId": "mentor-java", "miniBio": "Engenheira backend Java com Spring Boot e Kafka.",
     "areas": ["Java", "Spring Boot", "Microsserviços"], "status": "APPROVED"},
    {"mentorId": "mentor-js", "miniBio": "Fullstack JavaScript com Node.js e Vue.",
     "areas": ["JavaScript", "Node.js", "Frontend"], "status": "APPROVED"},
    {"mentorId": "mentor-pm", "miniBio": "Product manager em startups.",
     "areas": ["Produto", "Empreendedorismo"], "status": "APPROVED"},
]


def req(expertise=None, mentors=None, **extra):
    return MatchmakingRequest.model_validate({
        "menteeId": "mentee-1",
        "preferences": {"expertise": expertise if expertise is not None else ["Java", "Spring Boot"],
                        "availableTimes": None, "preferredLanguage": None, "sessionFormat": None},
        "availableMentors": mentors if mentors is not None else MENTORS,
        **extra,
    })


def ids(outcome):
    return [r.mentor_id for r in outcome.ranked]


def test_java_request_picks_java_mentor_not_javascript():
    out = rank_mentors(req(), provider=PROVIDER)
    assert ids(out)[0] == "mentor-java"
    assert out.best.score_breakdown.skills_overlap == 1.0
    js = next(r for r in out.ranked if r.mentor_id == "mentor-js")
    assert js.score_breakdown.skills_overlap == 0.0


def test_filter_records_reason_for_each_discard():
    mentors = MENTORS + [
        {"mentorId": "mentor-java", "miniBio": "dup", "areas": [], "status": "APPROVED"},
        {"mentorId": "mentee-1", "miniBio": "eu mesmo", "areas": ["Java"], "status": "APPROVED"},
        {"mentorId": "mentor-susp", "miniBio": "x", "areas": ["Java"], "status": "SUSPENDED"},
        {"mentorId": "mentor-old", "miniBio": "x", "areas": ["Java"], "status": "approved"},
        {"mentorId": None, "miniBio": "sem id", "areas": []},
        {"mentorId": "mentor-nostatus", "miniBio": "x", "areas": ["Java"]},
    ]
    eligible, discarded = filter_mentors(req(mentors=mentors, excludedMentorIds=["mentor-old"]))
    reasons = {(d.mentor_id, d.reason) for d in discarded}
    assert reasons == {
        ("mentor-java", "duplicate"),
        ("mentee-1", "self_match"),
        ("mentor-susp", "not_approved"),
        ("mentor-old", "excluded"),
        (None, "invalid"),
    }
    # Sem status conta como aprovado: a lista já vem do endpoint de aprovados.
    assert "mentor-nostatus" in [m.mentor_id for m in eligible]


def test_excluded_mentor_never_wins():
    out = rank_mentors(req(excludedMentorIds=["mentor-java"]), provider=PROVIDER)
    assert "mentor-java" not in ids(out)


def test_no_eligible_mentor_returns_empty_ranking():
    out = rank_mentors(req(mentors=[{"mentorId": "m", "status": "REJECTED"}]), provider=PROVIDER)
    assert out.best is None and out.discarded[0].reason == "not_approved"


def test_ties_are_deterministic_by_mentor_id():
    twin = {"miniBio": "Android com Kotlin.", "areas": ["Android", "Kotlin"], "status": "APPROVED"}
    mentors = [{"mentorId": "m_b", **twin}, {"mentorId": "m_a", **twin}]
    runs = [ids(rank_mentors(req(["Kotlin"], mentors), provider=PROVIDER)) for _ in range(3)]
    assert runs[0] == ["m_a", "m_b"] and all(r == runs[0] for r in runs)


def test_empty_expertise_still_returns_a_mentor_with_zero_score():
    out = rank_mentors(req(expertise=[]), provider=PROVIDER)
    assert out.best is not None
    assert out.best.total_score == 0.0
    assert out.query_text == ""


def test_description_enters_the_query_when_present():
    r = req(expertise=["Java"])
    r.preferences.description = "quero aprender Kafka"
    out = rank_mentors(r, provider=PROVIDER)
    assert "Kafka" in out.query_text and ids(out)[0] == "mentor-java"
