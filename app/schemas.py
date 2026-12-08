from datetime import datetime
from typing import Literal
from uuid import UUID
from pydantic import AliasChoices, BaseModel, Field, model_validator


class MatchFilters(BaseModel):
    language: str = Field(..., examples=["pt-BR"])
    format: Literal["online", "presencial", "hibrido"] = "online"
    availability_slots: list[str] = Field(default_factory=list)
    min_experience_years: int = Field(default=0, ge=0)


class MatchRequestCreate(BaseModel):
    mentee_need_text: str = Field(..., min_length=10)
    tags: list[str] = Field(default_factory=list)
    filters: MatchFilters
    limit: int = Field(default=3, ge=1, le=10)
    include_explanation: bool = False


class ScoreWeights(BaseModel):
    """Fonte única dos pesos padrão (CR-06). O ambiente sobrescreve via config.load_score_weights."""

    skills_overlap: float = Field(default=0.30, ge=0.0)
    semantic_similarity: float = Field(default=0.35, ge=0.0)
    seniority_fit: float = Field(default=0.15, ge=0.0)
    mentor_load: float = Field(default=0.10, ge=0.0)
    # CR-05: antes "goal_alignment"; mede horário + formato, não objetivos.
    availability_fit: float = Field(
        default=0.10,
        ge=0.0,
        validation_alias=AliasChoices("availability_fit", "goal_alignment"),
    )

    @model_validator(mode="after")
    def _positive_total(self) -> "ScoreWeights":
        if sum(self.model_dump().values()) <= 0:
            raise ValueError("A soma dos pesos precisa ser maior que zero.")
        return self


class ScoreBreakdown(BaseModel):
    skills_overlap: float = Field(..., ge=0.0, le=1.0)
    semantic_similarity: float = Field(..., ge=0.0, le=1.0)
    seniority_fit: float = Field(..., ge=0.0, le=1.0)
    mentor_load: float = Field(..., ge=0.0, le=1.0)
    # Aceita "goal_alignment" para ler decisões antigas gravadas no banco.
    availability_fit: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        validation_alias=AliasChoices("availability_fit", "goal_alignment"),
    )


class CandidateMatch(BaseModel):
    mentor_id: str
    name: str
    rank: int
    total_score: float = Field(..., ge=0.0, le=1.0)
    score_breakdown: ScoreBreakdown
    explanation: str | None = None


class MatchRequestAccepted(BaseModel):
    match_request_id: UUID
    status: Literal["processing", "completed", "failed"] = "processing"


class MatchResultResponse(BaseModel):
    match_request_id: UUID
    status: Literal["processing", "completed", "failed"]
    revalidation_status: Literal["validated", "unrevalidated", "pending"]
    algorithm_version: str
    candidates: list[CandidateMatch] = Field(default_factory=list)
    created_at: datetime


class MatchFeedbackCreate(BaseModel):
    mentor_id: str
    decision: Literal["accepted", "rejected"]
    reason: str | None = None


class MentorDecisionAudit(BaseModel):
    decision_id: UUID
    match_request_id: UUID
    mentor_id: str
    rank_position: int
    total_score: float
    score_breakdown: ScoreBreakdown
    algorithm_version: str
    weights: ScoreWeights | None = None  # CR-06: pesos usados nesta decisão
    created_at: datetime


DiscardReason = Literal["inactive", "no_slots", "missing_in_origin"]


class DiscardedCandidate(BaseModel):
    """CR-11: candidato recuperado pela busca e descartado na revalidação."""

    mentor_id: str
    reason: DiscardReason
    is_active: bool | None = None
    available_slots: int | None = None


class MentorProfileEvent(BaseModel):
    event_id: str = Field(..., min_length=3)
    version: int = Field(..., ge=1)
    mentor_id: str
    name: str
    bio: str
    skills: list[str] = Field(default_factory=list)
    language: str = "pt-BR"
    format: Literal["online", "presencial", "hibrido"] = "online"
    experience_years: int = Field(default=0, ge=0)
    current_load: int = Field(default=0, ge=0)
    max_load: int = Field(default=3, ge=1)
    availability_slots: list[str] = Field(default_factory=list)
    is_active: bool = True


class EventIngestionResult(BaseModel):
    event_id: str
    mentor_id: str
    version: int
    status: Literal["applied", "duplicate_ignored", "stale_version_ignored"]
    embedding_recomputed: bool = False
