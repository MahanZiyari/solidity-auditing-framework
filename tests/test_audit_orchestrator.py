"""
Unit and integration tests for Phase 3 Collaborative Multi-Agent Audit (MAF).

Covers:
- Schema validation for AuditorStepOutput, ExpertStepOutput, and mandatory 5 classes
- AST-boundary source chunking for contracts exceeding 100 KB (Directive Section 5)
- Step-level static signal extraction (`problem_lines`, `sends_eth`, `state_variables_written`)
- End-to-end MAF `SequentialBuilder` dialogue between Auditor (T=0.7) and SPE (T=0.2)
- Retry recovery on malformed JSON / invalid schema inside MAF adapters
- Exhaustion failure (`AuditOrchestrationError`) and CLI smoke execution (`--mock`)
"""
import json
import unittest
from pathlib import Path

from src.audit.maf_orchestrator import (
    AuditOrchestrationError,
    AuditOrchestrator,
    build_default_mock_audit_responses,
    main as orchestrator_main,
)
from src.audit.prompts import (
    SOURCE_SIZE_THRESHOLD_BYTES,
    chunk_source_by_ast,
    extract_step_static_focus,
)
from src.audit.schema import (
    AuditorStepOutput,
    AuditValidationError,
    ExpertStepOutput,
    Phase3Output,
    validate_auditor_output,
    validate_expert_output,
)
from src.common.llm_client import MockLLMClient


class TestPhase3SchemasAndChunking(unittest.TestCase):
    """Tests for Phase 3 strict schemas and >100 KB AST chunking."""

    def test_valid_auditor_and_expert_outputs(self):
        aud_raw = {
            "step_number": 1,
            "focus_area": "reentrancy",
            "candidates": [
                {
                    "candidate_id": "STEP1-CAND1",
                    "step_number": 1,
                    "function_name": "withdraw",
                    "category": "reentrancy",
                    "rationale": "External call at line 14 precedes balances[msg.sender] update at line 17.",
                    "preliminary_severity": "High",
                    "line_numbers": [14, 17],
                    "evidence_flags": ["sends_eth", "external_call"],
                }
            ],
            "step_notes": "Checked withdraw().",
        }
        aud_model = validate_auditor_output(aud_raw)
        self.assertIsInstance(aud_model, AuditorStepOutput)
        self.assertEqual(aud_model.candidates[0].category.value, "reentrancy")

        exp_raw = {
            "step_number": 1,
            "assessments": [
                {
                    "candidate_id": "STEP1-CAND1",
                    "verdict": "confirmed",
                    "state_change_after_call": True,
                    "modifier_guards_effective": False,
                    "verified_state_variables_written": ["balances"],
                    "adjusted_severity": "High",
                    "technical_verification": "Confirmed CEI violation via Slither state_variables_written.",
                }
            ],
            "summary": "Confirmed reentrancy.",
        }
        exp_model = validate_expert_output(exp_raw)
        self.assertIsInstance(exp_model, ExpertStepOutput)
        self.assertEqual(exp_model.assessments[0].verdict, "confirmed")

    def test_invalid_category_rejected(self):
        bad_aud = {
            "step_number": 1,
            "focus_area": "unknown",
            "candidates": [
                {
                    "candidate_id": "STEP1-CAND1",
                    "step_number": 1,
                    "function_name": "foo",
                    "category": "unsupported_bug_type",
                    "rationale": "Bad category",
                    "preliminary_severity": "Low",
                }
            ],
        }
        with self.assertRaises(AuditValidationError):
            validate_auditor_output(bad_aud)

    def test_chunk_source_under_and_over_100kb(self):
        small_src = "pragma solidity ^0.8.0;\ncontract Small {\n    function a() public {}\n}\n"
        payload = {
            "function_signals": [
                {"function": "targetFn", "lines": {"start": 52, "end": 55}, "flags": []}
            ]
        }

        formatted_small, was_chunked_small = chunk_source_by_ast(small_src, ["targetFn"], payload)
        self.assertFalse(was_chunked_small)
        self.assertIn("contract Small", formatted_small)

        # Build a >100 KB contract where targetFn sits at lines 52-55
        header_lines = ["pragma solidity ^0.8.0;", "contract Huge {"] + [f"    uint256 v{i};" for i in range(49)]
        fn_lines = [
            "    function targetFn() public {",
            "        // critical logic",
            "        msg.sender.call{value: 1}('');",
            "    }",
        ]
        # Pad with >100 KB of trailing comments/functions
        padding_lines = ["    // " + ("x" * 200) for _ in range(600)] + ["}"]
        huge_src = "\n".join(header_lines + fn_lines + padding_lines)
        self.assertGreater(len(huge_src.encode("utf-8")), SOURCE_SIZE_THRESHOLD_BYTES)

        formatted_huge, was_chunked_huge = chunk_source_by_ast(huge_src, ["targetFn"], payload)
        self.assertTrue(was_chunked_huge)
        self.assertIn("CHUNKED SOURCE", formatted_huge)
        self.assertIn("Function Slice: targetFn (lines 52-55)", formatted_huge)
        self.assertIn("critical logic", formatted_huge)
        self.assertLess(len(formatted_huge.encode("utf-8")), len(huge_src.encode("utf-8")))


class TestAuditOrchestratorMAF(unittest.TestCase):
    """Tests for Microsoft Agent Framework sequential orchestration."""

    def setUp(self):
        self.source_code = Path("contracts/SimpleVault.sol").read_text(encoding="utf-8")
        self.unified_payload = {
            "audit_subject": {
                "primary_contract": "SimpleVault",
                "solc_version": "0.8.0",
                "capabilities": ["syntactic_facts", "semantic_facts", "call_graph", "read_write_maps"],
            },
            "semantic_facts": {
                "summary": {"total_findings": 1, "high_impact": 1, "medium_impact": 0, "low_informational_impact": 0},
                "detectors_findings": [
                    {
                        "check": "reentrancy-eth",
                        "impact": "High",
                        "confidence": "Medium",
                        "first_element": "withdraw",
                        "problem_lines": [14, 17],
                        "description": "Reentrancy in withdraw",
                    }
                ],
                "state_variables": [{"name": "balances", "type": "mapping(address => uint256)", "visibility": "public"}],
                "call_graph": [{"from": "SimpleVault.withdraw(uint256)", "to": "address(msg.sender).call"}],
            },
            "syntactic_facts": {"syntax_errors": [], "implicit_visibility": []},
            "function_signals": [
                {
                    "function": "withdraw",
                    "visibility": "public",
                    "flags": ["external_call", "sends_eth", "writes_state", "state_changing"],
                    "state_variables_read": ["balances"],
                    "state_variables_written": ["balances"],
                    "external_calls": ["address(msg.sender).call"],
                    "modifiers": [],
                    "lines": {"start": 11, "end": 18},
                    "finding_count": 1,
                    "findings": [{"check": "reentrancy-eth", "impact": "High", "problem_lines": [14, 17]}],
                }
            ],
        }
        self.audit_plan = {
            "contract_name": "SimpleVault",
            "risk_assessment_summary": "High risk reentrancy in withdraw().",
            "audit_plan": [
                {
                    "step_number": 1,
                    "focus_area": "reentrancy",
                    "target_functions": ["withdraw"],
                    "key_rationale": "sends_eth before state update",
                    "recommended_checks": ["Check CEI order"],
                },
                {
                    "step_number": 2,
                    "focus_area": "access_control",
                    "target_functions": ["withdraw"],
                    "key_rationale": "Verify authorization checks",
                    "recommended_checks": ["Check msg.sender ownership"],
                },
                {
                    "step_number": 3,
                    "focus_area": "unchecked_calls",
                    "target_functions": ["withdraw"],
                    "key_rationale": "Verify call() return check",
                    "recommended_checks": ["Check require(success)"],
                },
            ],
        }

    def test_extract_step_static_focus(self):
        focus = extract_step_static_focus(self.unified_payload, ["withdraw"])
        self.assertEqual(focus["sends_eth_functions"], ["withdraw"])
        self.assertEqual(focus["flagged_problem_lines"], {"withdraw": [14, 17]})

    def test_maf_sequential_execution_temperatures_and_chaining(self):
        """Verify MAF executes Auditor (T=0.7) -> Expert (T=0.2) sequentially across all steps."""
        aud_resps, exp_resps = build_default_mock_audit_responses(self.audit_plan, self.unified_payload)
        aud_client = MockLLMClient(responses=aud_resps)
        exp_client = MockLLMClient(responses=exp_resps)

        orchestrator = AuditOrchestrator(
            auditor_client=aud_client,
            expert_client=exp_client,
            auditor_model="deepseek-chat",
            expert_model="gpt-4o",
        )

        progress_events = []
        result = orchestrator.run(
            contract_name="SimpleVault",
            source_code=self.source_code,
            unified_payload=self.unified_payload,
            audit_plan=self.audit_plan,
            on_step_complete=lambda idx, total, bundle: progress_events.append((idx, total)),
        )

        self.assertIsInstance(result, Phase3Output)
        self.assertEqual(result.orchestrator, "microsoft_agent_framework")
        self.assertEqual(result.total_steps_executed, 3)
        self.assertEqual(len(result.candidate_findings), 3)
        self.assertEqual(len(result.dialogue_history), 6)
        self.assertEqual(progress_events, [(1, 3), (2, 3), (3, 3)])

        # Verify exact temperature enforcement
        self.assertEqual(aud_client.call_count, 3)
        self.assertEqual(exp_client.call_count, 3)
        self.assertAlmostEqual(aud_client.call_history[0]["temperature"], 0.7)
        self.assertAlmostEqual(exp_client.call_history[0]["temperature"], 0.2)

        # Verify Expert received Auditor's output through MAF SequentialBuilder channel
        expert_first_prompt = exp_client.call_history[0]["user_prompt"]
        self.assertIn("Prior Agent Output (Auditor)", expert_first_prompt)
        self.assertIn("STEP1-CAND1", expert_first_prompt)

    def test_maf_agent_retry_recovery_on_malformed_json(self):
        """Verify per-agent retry recovery when Auditor or Expert emits malformed JSON."""
        single_step_plan = {
            "contract_name": "SimpleVault",
            "risk_assessment_summary": "Single step test",
            "audit_plan": [self.audit_plan["audit_plan"][0]],
        }
        aud_resps, exp_resps = build_default_mock_audit_responses(single_step_plan, self.unified_payload)

        # Inject broken JSON on attempt 1 for Auditor and invalid schema on attempt 1 for Expert
        aud_client = MockLLMClient(responses=["{broken_json", aud_resps[0]])
        exp_client = MockLLMClient(responses=[{"wrong": "schema"}, exp_resps[0]])

        orchestrator = AuditOrchestrator(
            auditor_client=aud_client,
            expert_client=exp_client,
            max_retries=3,
        )

        result = orchestrator.run(
            contract_name="SimpleVault",
            source_code=self.source_code,
            unified_payload=self.unified_payload,
            audit_plan=single_step_plan,
        )

        self.assertEqual(aud_client.call_count, 2)
        self.assertEqual(exp_client.call_count, 2)
        self.assertIn("CRITICAL SCHEMA CORRECTION REQUIRED", aud_client.call_history[1]["user_prompt"])
        self.assertIn("CRITICAL SCHEMA CORRECTION REQUIRED", exp_client.call_history[1]["user_prompt"])
        self.assertEqual(result.candidate_findings[0]["expert_verdict"], "confirmed")

    def test_maf_max_retries_exhaustion_raises_orchestration_error(self):
        single_step_plan = {
            "contract_name": "SimpleVault",
            "risk_assessment_summary": "Failure test",
            "audit_plan": [self.audit_plan["audit_plan"][0]],
        }
        aud_client = MockLLMClient(responses=["{bad1", "{bad2", "{bad3"])
        exp_client = MockLLMClient(responses=[])

        orchestrator = AuditOrchestrator(
            auditor_client=aud_client,
            expert_client=exp_client,
            max_retries=3,
        )

        with self.assertRaises(AuditOrchestrationError):
            orchestrator.run(
                contract_name="SimpleVault",
                source_code=self.source_code,
                unified_payload=self.unified_payload,
                audit_plan=single_step_plan,
            )
        self.assertEqual(aud_client.call_count, 3)

    def test_cli_smoke_mock(self):
        """Verify `python -m src.audit_orchestrator --contract contracts/SimpleVault.sol --mock`."""
        exit_code = orchestrator_main(["--contract", "contracts/SimpleVault.sol", "--mock"])
        self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
