"""
Schema definitions and validators for Phase 3 Collaborative Multi-Agent Audit.

Defines strict, JSON-serializable data contracts for:
- Target vulnerability taxonomy (5 mandatory classes from Directive v2)
- CandidateVulnerability records produced by the Auditor Agent
- Cross-examination verdicts produced by the Solidity Programming Expert (SPE)
- Shared execution context (`AuditContext`) passed across the MAF workflow
- Final Phase 3 output bundle consumed by Phase 4 Adversarial Critic
"""
from __future__ import annotations

import json
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class VulnerabilityCategory(str, Enum):
    """Mandatory 5 Solidity vulnerability classes defined in Directive Section 1.2."""

    REENTRANCY = "reentrancy"
    ACCESS_CONTROL = "access_control"
    ARITHMETIC = "arithmetic"
    UNCHECKED_CALLS = "unchecked_calls"
    TIME_DEPENDENCY = "time_dependency"


class SeverityLevel(str, Enum):
    """Standard audit severity classification."""

    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"
    INFORMATIONAL = "Informational"


class CandidateVulnerability(BaseModel):
    """
    Structured vulnerability candidate emitted by the Auditor Agent (Task 3.2)
    and refined/cross-examined by the Solidity Programming Expert (Task 3.3).
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    candidate_id: str = Field(
        ...,
        min_length=1,
        description="Unique step-scoped candidate identifier (e.g. 'STEP1-CAND1').",
    )
    step_number: int = Field(
        ...,
        ge=1,
        le=5,
        description="Plan step index (1 to 5) that surfaced this candidate.",
    )
    function_name: str = Field(
        ...,
        min_length=1,
        description="Target contract or function name where the issue originates.",
    )
    category: VulnerabilityCategory = Field(
        ...,
        description="One of the 5 mandatory vulnerability classes.",
    )
    rationale: str = Field(
        ...,
        min_length=1,
        description="Technical reasoning citing static flags, control flow, and source lines.",
    )
    preliminary_severity: SeverityLevel = Field(
        ...,
        description="Initial severity assessment prior to Phase 4 adversarial critique.",
    )
    line_numbers: List[int] = Field(
        default_factory=list,
        description="1-based source line numbers implicated in the finding.",
    )
    evidence_flags: List[str] = Field(
        default_factory=list,
        description="Phase 1 static flags supporting the finding (e.g. 'sends_eth', 'problem_lines').",
    )


class AuditorStepOutput(BaseModel):
    """Strict JSON schema for a single Auditor Agent turn on one audit plan step."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    step_number: int = Field(..., ge=1, le=5)
    focus_area: str = Field(..., min_length=1)
    candidates: List[CandidateVulnerability] = Field(
        default_factory=list,
        description="Candidate vulnerabilities discovered while executing this plan step.",
    )
    step_notes: str = Field(
        default="",
        description="Concise technical summary of functions inspected in this step.",
    )


class ExpertAssessment(BaseModel):
    """Cross-examination verdict issued by the Solidity Programming Expert (SPE) per candidate."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    candidate_id: str = Field(..., min_length=1)
    verdict: Literal["confirmed", "needs_review", "rejected"] = Field(
        ...,
        description="SPE semantic verification outcome.",
    )
    state_change_after_call: Optional[bool] = Field(
        default=None,
        description="Whether state mutation occurs after external call (for CEI verification).",
    )
    modifier_guards_effective: Optional[bool] = Field(
        default=None,
        description="Whether access control or mutex modifiers adequately protect the path.",
    )
    verified_state_variables_written: List[str] = Field(
        default_factory=list,
        description="State variables mutated along the execution path, cross-checked against Phase 1 metadata.",
    )
    adjusted_severity: SeverityLevel = Field(
        ...,
        description="Severity calibrated by EVM/compiler semantics.",
    )
    technical_verification: str = Field(
        ...,
        min_length=1,
        description="EVM-level semantic justification confirming or refuting the Auditor's claim.",
    )


class ExpertStepOutput(BaseModel):
    """Strict JSON schema for a single Solidity Programming Expert turn on one audit plan step."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    step_number: int = Field(..., ge=1, le=5)
    assessments: List[ExpertAssessment] = Field(
        default_factory=list,
        description="Semantic cross-examination results aligned to Auditor candidates.",
    )
    summary: str = Field(
        default="",
        description="Step-level semantic invariant verification summary.",
    )


class DialogueTurnRecord(BaseModel):
    """Audit trail entry capturing one agent turn in the MAF sequential dialogue."""

    model_config = ConfigDict(extra="forbid")

    step_number: int = Field(..., ge=1, le=5)
    agent_role: Literal["auditor", "solidity_expert"]
    model_id: str
    temperature: float
    raw_json: Dict[str, Any]


class AuditContext(BaseModel):
    """
    Shared execution context state maintained across Phase 3 MAF sequential dialogue
    (Directive Task 3.1).
    """

    model_config = ConfigDict(extra="forbid")

    contract_name: str = Field(..., min_length=1)
    source_code: str = Field(..., description="Raw Solidity source text (chunked if > 100 KB).")
    unified_payload: Dict[str, Any] = Field(
        default_factory=dict,
        description="Merged Slither semantic metadata and ANTLR syntactic facts.",
    )
    audit_plan: Dict[str, Any] = Field(
        ...,
        description="Validated Phase 2 PlannerOutput dictionary.",
    )
    current_step_index: int = Field(
        default=0,
        ge=0,
        description="Zero-based pointer to the active step in audit_plan['audit_plan'].",
    )
    candidate_findings: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Aggregated candidate records enriched with SPE cross-examination verdicts.",
    )
    dialogue_history: List[DialogueTurnRecord] = Field(
        default_factory=list,
        description="Ordered transcript of MAF sequential Auditor -> Expert exchanges.",
    )


class Phase3Output(BaseModel):
    """Top-level Phase 3 result artifact consumed by Phase 4 Adversarial Critic and UI."""

    model_config = ConfigDict(extra="forbid")

    contract_name: str = Field(..., min_length=1)
    orchestrator: str = Field(default="microsoft_agent_framework")
    auditor_model: str
    expert_model: str
    total_steps_executed: int = Field(..., ge=0)
    candidate_findings: List[Dict[str, Any]] = Field(default_factory=list)
    dialogue_history: List[DialogueTurnRecord] = Field(default_factory=list)
    chunked_source: bool = Field(
        default=False,
        description="True when source exceeded 100 KB and AST function-level chunking was applied.",
    )


class AuditValidationError(Exception):
    """Raised when Phase 3 agent output fails JSON decoding or schema validation."""

    def __init__(self, message: str, errors: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.message = message
        self.errors = errors or []

    def __str__(self) -> str:
        if not self.errors:
            return self.message
        details = "\n".join(
            f" - {err.get('loc', 'root')}: {err.get('msg', 'invalid')}"
            for err in self.errors
        )
        return f"{self.message}\nValidation errors:\n{details}"


def _parse_and_validate(data: Union[dict[str, Any], str], model_cls: type[BaseModel]) -> Any:
    """Parse JSON if string and validate against the given Pydantic model class."""
    if isinstance(data, str):
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError as exc:
            raise AuditValidationError(
                f"Malformed JSON string: {exc.msg} at line {exc.lineno} col {exc.colno}"
            ) from exc
    elif isinstance(data, dict):
        parsed = data
    else:
        raise AuditValidationError(f"Expected dict or JSON string, received {type(data).__name__}")

    try:
        return model_cls.model_validate(parsed)
    except ValidationError as exc:
        formatted = [
            {
                "loc": " -> ".join(str(p) for p in err.get("loc", [])),
                "msg": err.get("msg", ""),
                "type": err.get("type", ""),
            }
            for err in exc.errors()
        ]
        raise AuditValidationError(
            f"{model_cls.__name__} failed schema validation with {len(formatted)} error(s).",
            errors=formatted,
        ) from exc


def validate_auditor_output(data: Union[dict[str, Any], str]) -> AuditorStepOutput:
    """Validate raw Auditor Agent output against AuditorStepOutput."""
    return _parse_and_validate(data, AuditorStepOutput)


def validate_expert_output(data: Union[dict[str, Any], str]) -> ExpertStepOutput:
    """Validate raw Solidity Expert output against ExpertStepOutput."""
    return _parse_and_validate(data, ExpertStepOutput)
