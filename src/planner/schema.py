"""
Schema definition and validation for Phase 2 Planner Agent.

Enforces strict structural constraints on the audit plan produced by the
Planner Agent in accordance with Technical Execution Directive v2.
"""
from __future__ import annotations

import json
from typing import Any, List, Union
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class AuditPlanStep(BaseModel):
    """A single focused audit step within the overall plan."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    step_number: int = Field(
        ...,
        ge=1,
        le=5,
        description="Sequential index of the audit step (1 to 5)",
    )
    focus_area: str = Field(
        ...,
        min_length=1,
        description="Primary focus area or vulnerability category (e.g. reentrancy, access_control)",
    )
    target_functions: List[str] = Field(
        default_factory=list,
        description="List of contract function names under examination in this step",
    )
    key_rationale: str = Field(
        ...,
        min_length=1,
        description="Technical justification grounded in static analysis signals",
    )
    recommended_checks: List[str] = Field(
        default_factory=list,
        description="Actionable verification checks and invariant tests recommended for auditors",
    )


class PlannerOutput(BaseModel):
    """Top-level structured output of the Planner Agent."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    contract_name: str = Field(
        ...,
        min_length=1,
        description="Target contract identifier",
    )
    risk_assessment_summary: str = Field(
        ...,
        min_length=1,
        description="Executive summary synthesizing Slither and ANTLR static analysis flags",
    )
    audit_plan: List[AuditPlanStep] = Field(
        ...,
        min_length=3,
        max_length=5,
        description="Ordered sequence of 3 to 5 focused audit steps",
    )

    @field_validator("audit_plan")
    @classmethod
    def validate_audit_plan_steps(cls, steps: List[AuditPlanStep]) -> List[AuditPlanStep]:
        step_numbers = [s.step_number for s in steps]
        if len(step_numbers) != len(set(step_numbers)):
            raise ValueError(f"Duplicate step numbers found in audit_plan: {step_numbers}")
        return steps


# Standard JSON Schema (Draft 2020-12 compatible) derived from Pydantic models
PLANNER_OUTPUT_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "PlannerOutput",
    "type": "object",
    "properties": {
        "contract_name": {
            "type": "string",
            "minLength": 1,
            "description": "Target contract identifier",
        },
        "risk_assessment_summary": {
            "type": "string",
            "minLength": 1,
            "description": "Executive summary synthesizing Slither and ANTLR static analysis flags",
        },
        "audit_plan": {
            "type": "array",
            "minItems": 3,
            "maxItems": 5,
            "description": "Ordered sequence of 3 to 5 focused audit steps",
            "items": {
                "type": "object",
                "properties": {
                    "step_number": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 5,
                        "description": "Sequential index of the audit step (1 to 5)",
                    },
                    "focus_area": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Primary focus area or vulnerability category",
                    },
                    "target_functions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of contract function names under examination",
                    },
                    "key_rationale": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Technical justification grounded in static analysis signals",
                    },
                    "recommended_checks": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Actionable verification checks and invariant tests",
                    },
                },
                "required": [
                    "step_number",
                    "focus_area",
                    "target_functions",
                    "key_rationale",
                    "recommended_checks",
                ],
                "additionalProperties": False,
            },
        },
    },
    "required": [
        "contract_name",
        "risk_assessment_summary",
        "audit_plan",
    ],
    "additionalProperties": False,
}


class PlanValidationError(Exception):
    """Raised when planner output fails JSON parsing or schema validation."""

    def __init__(self, message: str, errors: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.message = message
        self.errors = errors or []

    def __str__(self) -> str:
        if not self.errors:
            return self.message
        error_details = "\n".join(
            f" - {err.get('loc', 'root')}: {err.get('msg', 'invalid')}"
            for err in self.errors
        )
        return f"{self.message}\nValidation errors:\n{error_details}"


def validate_planner_output(data: Union[dict[str, Any], str]) -> PlannerOutput:
    """
    Validate raw dict or JSON string against PlannerOutput schema.

    Returns:
        PlannerOutput instance if valid.

    Raises:
        PlanValidationError: If JSON is invalid or schema constraints are violated.
    """
    if isinstance(data, str):
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError as exc:
            raise PlanValidationError(
                f"Malformed JSON string: {exc.msg} at line {exc.lineno} col {exc.colno}"
            ) from exc
    elif isinstance(data, dict):
        parsed = data
    else:
        raise PlanValidationError(
            f"Expected dict or JSON string, received {type(data).__name__}"
        )

    try:
        return PlannerOutput.model_validate(parsed)
    except ValidationError as exc:
        formatted_errors = [
            {
                "loc": " -> ".join(str(p) for p in err.get("loc", [])),
                "msg": err.get("msg", ""),
                "type": err.get("type", ""),
            }
            for err in exc.errors()
        ]
        raise PlanValidationError(
            f"Planner output failed schema validation with {len(formatted_errors)} error(s).",
            errors=formatted_errors,
        ) from exc
