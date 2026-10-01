from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EvidenceFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    organism: list[str] | None = Field(default=None, max_length=25)
    evidence_type: list[str] | None = Field(default=None, max_length=25)
    assertion_type: list[str] | None = Field(default=None, max_length=25)

    @field_validator("organism", "evidence_type", "assertion_type")
    @classmethod
    def validate_values(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        if not value or any(not item.strip() for item in value):
            raise ValueError("must be a non-empty list of non-empty strings")
        return [item.strip() for item in value]

    def as_dict(self) -> dict[str, list[str]]:
        return self.model_dump(exclude_none=True)


class EvidenceSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4096)
    top_k: int = Field(default=8, ge=1)
    filters: EvidenceFilters | None = None


class RetrievedEvidence(BaseModel):
    canonical_evidence_id: str
    paper_id: str | None = None
    paper_title: str | None = None
    paper_year: int | None = None
    paper_doi: str | None = None
    experiment_map_id: str | None = None
    experiment_scope_id: str | None = None
    evidence_text: str
    evidence_type: str | None = None
    evidence_role_in_paper: str | None = None
    assertion_type: str | None = None
    organism: str | None = None
    population: str | None = None
    intervention_or_exposure: str | None = None
    comparator: str | None = None
    outcomes: list[str] | None = None
    duration: str | None = None
    timepoint: str | None = None
    quantitative_data: Any = None
    source_block_ids: list[str] = Field(default_factory=list)
    observations: Any = None


class EvidenceSearchResult(BaseModel):
    rank: int
    score: float
    evidence: RetrievedEvidence


class SearchMetadata(BaseModel):
    index_version: str
    retrieval_pipeline: str = "dense_bge_m3_v1"
    took_ms: int


class EvidenceSearchResponse(BaseModel):
    request_id: str
    results: list[EvidenceSearchResult]
    metadata: SearchMetadata


class EvidenceCorpusStats(BaseModel):
    collection: str
    evidence_count: int = Field(ge=0)
    paper_count: int = Field(ge=0)
