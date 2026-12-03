"""
Phase 3: Collaborative Multi-Agent Audit Execution via Microsoft Agent Framework (MAF).

Exports:
- AuditOrchestrator, AuditOrchestrationError
- AuditContext, Phase3Output, CandidateVulnerability, AuditorStepOutput, ExpertStepOutput
- LLMClientChatAdapter (bridges BaseLLMClient into MAF BaseChatClient)
"""
from src.audit.schema import (
    AuditContext,
    AuditorStepOutput,
    AuditValidationError,
    CandidateVulnerability,
    DialogueTurnRecord,
    ExpertAssessment,
    ExpertStepOutput,
    Phase3Output,
    SeverityLevel,
    VulnerabilityCategory,
    validate_auditor_output,
    validate_expert_output,
)
from src.audit.maf_orchestrator import (
    AuditOrchestrationError,
    AuditOrchestrator,
    LLMClientChatAdapter,
    build_default_mock_audit_responses,
)

__all__ = [
    "AuditContext",
    "AuditorStepOutput",
    "AuditValidationError",
    "CandidateVulnerability",
    "DialogueTurnRecord",
    "ExpertAssessment",
    "ExpertStepOutput",
    "Phase3Output",
    "SeverityLevel",
    "VulnerabilityCategory",
    "validate_auditor_output",
    "validate_expert_output",
    "AuditOrchestrationError",
    "AuditOrchestrator",
    "LLMClientChatAdapter",
    "build_default_mock_audit_responses",
]
