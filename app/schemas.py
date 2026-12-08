"""Contrato HTTP e modelos internos.

O contrato de POST /api/v1/matchmaking segue o que o Mentorship já envia
(HttpMatchmakingClient / ExternalModels.java): campos em camelCase, campos extras
ignorados e listas nulas tratadas como vazias.
"""
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_MENTORS_PER_REQUEST = 500


class _Contract(BaseModel):
    # Tolerante a campos novos do Mentorship/Profile (ex.: approvedAt).
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


def _none_to_list(value: Any) -> Any:
    return [] if value is None else value


class MentorshipPreferences(_Contract):
    """Espelha br.com.uberhub.mentorship.model.MentorshipPreferences."""

    expertise: list[str] = Field(default_factory=list, examples=[["Java", "Spring Boot"]])
    available_times: list[str] = Field(default_factory=list, alias="availableTimes")
    preferred_language: str | None = Field(default=None, alias="preferredLanguage")
    session_format: str | None = Field(default=None, alias="sessionFormat")
    # Ainda não existe no Mentorship (lacuna listada no README do projeto).
    # Se chegar, entra na consulta semântica junto com a expertise.
    description: str | None = Field(default=None, max_length=2000)

    _lists = field_validator("expertise", "available_times", mode="before")(_none_to_list)

    @field_validator("expertise", "available_times")
    @classmethod
    def _strip_items(cls, items: list[str]) -> list[str]:
        return [i.strip() for i in items if i and i.strip()]


class AvailableMentor(_Contract):
    """Espelha ExternalModels.MentorProfileDto (vem do Profile)."""

    mentor_id: str | None = Field(default=None, alias="mentorId")
    mini_bio: str | None = Field(default=None, alias="miniBio")
    areas: list[str] = Field(default_factory=list)
    scheduling_link: str | None = Field(default=None, alias="schedulingLink")
    status: str | None = None

    _areas = field_validator("areas", mode="before")(_none_to_list)


class MatchmakingRequest(_Contract):
    """Espelha ExternalModels.MatchmakingRequest, mais dois campos opcionais (CR-12)."""

    mentee_id: str = Field(..., min_length=1, alias="menteeId")
    preferences: MentorshipPreferences = Field(default_factory=MentorshipPreferences)
    available_mentors: list[AvailableMentor] = Field(
        ..., alias="availableMentors", max_length=MAX_MENTORS_PER_REQUEST
    )
    # CR-12 (opcionais; o Mentorship atual não envia):
    mentorship_id: str | None = Field(default=None, alias="mentorshipId")
    excluded_mentor_ids: list[str] = Field(default_factory=list, alias="excludedMentorIds")

    _excluded = field_validator("excluded_mentor_ids", mode="before")(_none_to_list)

    @field_validator("preferences", mode="before")
    @classmethod
    def _null_preferences(cls, value: Any) -> Any:
        return {} if value is None else value


Confidence = Literal["high", "medium", "low"]


class MatchmakingResponse(BaseModel):
    """Espelha ExternalModels.MatchmakingResponse: {mentorId, matchScore, confidence}."""

    model_config = ConfigDict(populate_by_name=True)

    mentor_id: str = Field(..., serialization_alias="mentorId")
    match_score: float = Field(..., ge=0.0, le=1.0, serialization_alias="matchScore")
    confidence: Confidence


class ErrorResponse(BaseModel):
    """Mesmo formato do GlobalExceptionHandler do Mentorship."""

    status: int
    error: str
    message: str
    path: str
    timestamp: str


class ScoreWeights(BaseModel):
    """Fonte única dos pesos padrão (CR-06). O ambiente sobrescreve via config.load_score_weights.

    Só entram sinais que o Profile fornece (miniBio e areas). Senioridade, carga e
    disponibilidade saíram: nenhum serviço tem esses dados.
    """

    skills_overlap: float = Field(default=0.35, ge=0.0)
    semantic_similarity: float = Field(default=0.45, ge=0.0)
    lexical_coverage: float = Field(default=0.20, ge=0.0)

    @model_validator(mode="after")
    def _positive_total(self) -> "ScoreWeights":
        if sum(self.model_dump().values()) <= 0:
            raise ValueError("A soma dos pesos precisa ser maior que zero.")
        return self


class ScoreBreakdown(BaseModel):
    skills_overlap: float = Field(..., ge=0.0, le=1.0)
    semantic_similarity: float = Field(..., ge=0.0, le=1.0)
    lexical_coverage: float = Field(..., ge=0.0, le=1.0)
    cosine_raw: float
    rrf: float = Field(..., ge=0.0)


class RankedMentor(BaseModel):
    mentor_id: str
    rank: int
    total_score: float = Field(..., ge=0.0, le=1.0)
    score_breakdown: ScoreBreakdown


DiscardReason = Literal["not_approved", "self_match", "duplicate", "excluded", "invalid"]


class DiscardedCandidate(BaseModel):
    """CR-11: mentor recebido e descartado antes do ranking, com o motivo."""

    mentor_id: str | None
    reason: DiscardReason
    profile_status: str | None = None


# --- Auditoria (somente leitura, ROLE_ADMIN/ROLE_SERVICE) ---------------------


class MatchRequestAudit(BaseModel):
    match_request_id: UUID
    mentee_id: str | None
    mentorship_id: str | None
    correlation_id: str | None
    status: str  # completed | no_match | failed (linhas antigas: processing)
    chosen_mentor_id: str | None
    failure_reason: str | None
    algorithm_version: str
    duration_ms: int | None
    created_at: datetime
    ranking: list[dict[str, Any]] = Field(default_factory=list)
    discards: list[DiscardedCandidate] = Field(default_factory=list)


class MentorDecisionAudit(BaseModel):
    decision_id: UUID
    match_request_id: UUID
    mentor_id: str
    rank_position: int
    total_score: float
    # dict: decisões antigas (v0.5.0) têm outro formato de breakdown e de pesos.
    score_breakdown: dict[str, Any]
    weights: dict[str, Any] | None = None
    algorithm_version: str
    created_at: datetime
