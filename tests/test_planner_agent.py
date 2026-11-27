"""
Unit and integration tests for Phase 2 Planner Agent (Task 2.3).
"""
import json
import unittest
from pathlib import Path

from src.common.llm_client import (
    LLMAPIError,
    MockLLMClient,
)
from src.planner.planner_agent import (
    PlannerAgent,
    PlanningFailedError,
    _build_default_mock_plan,
)
from src.planner.prompt import (
    create_planner_prompt,
    create_retry_prompt,
    load_phase1_payload,
)
from src.planner.schema import PlannerOutput


class TestPlannerAgent(unittest.TestCase):
    """Test suite covering PlannerAgent execution, retries, and ingestion."""

    def setUp(self):
        self.sample_metadata = {
            "status": "success",
            "contract_file": "contracts/SimpleVault.sol",
            "solc_version": "0.8.20",
            "summary": {
                "total_findings": 2,
                "high_impact": 1,
                "medium_impact": 1,
                "low_informational_impact": 0,
            },
            "detectors_findings": [
                {
                    "check": "reentrancy-eth",
                    "impact": "High",
                    "confidence": "Medium",
                    "description": "SimpleVault.withdraw() sends eth before state update",
                    "first_element": "withdraw",
                    "lines": {"start": 10, "end": 15},
                    "problem_lines": [12, 14],
                }
            ],
            "structural_metadata": {
                "contract_name": "SimpleVault",
                "kind": "contract",
                "inheritance": [],
                "state_variables": [
                    {"name": "balances", "type": "mapping(address => uint256)", "visibility": "public"},
                    {"name": "owner", "type": "address", "visibility": "public"},
                ],
                "functions": [
                    {
                        "name": "withdraw",
                        "visibility": "public",
                        "is_payable": False,
                        "replaces": [],
                        "modifiers": [],
                        "state_variables_read": ["balances"],
                        "state_variables_written": ["balances"],
                        "calls": [],
                        "external_calls": ["msg.sender.call{value: amount}('')"],
                        "sends_eth": True,
                        "lines": {"start": 10, "end": 15},
                    }
                ],
                "call_graph": [],
            },
        }

        self.sample_ast = {
            "status": "success",
            "contracts": [
                {
                    "name": "SimpleVault",
                    "kind": "contract",
                    "inheritance": [],
                    "functions": [
                        {
                            "name": "withdraw",
                            "kind": "function",
                            "visibility": "public",
                            "visibility_explicit": True,
                            "has_body": True,
                        }
                    ],
                }
            ],
            "syntax_errors": [],
        }

        self.valid_plan_data = _build_default_mock_plan("SimpleVault")

    def test_single_pass_success(self):
        """Planner successfully validates output on the first attempt."""
        mock_client = MockLLMClient(responses=[self.valid_plan_data])
        agent = PlannerAgent(llm_client=mock_client)

        result = agent.plan(
            contract_target="SimpleVault",
            metadata=self.sample_metadata,
            ast=self.sample_ast,
        )

        self.assertIsInstance(result, PlannerOutput)
        self.assertEqual(result.contract_name, "SimpleVault")
        self.assertEqual(len(result.audit_plan), 3)
        self.assertEqual(mock_client.call_count, 1)
        self.assertEqual(len(agent.execution_log), 1)
        self.assertEqual(agent.execution_log[0]["status"], "success")

    def test_retry_recovery_from_schema_failure(self):
        """Planner recovers on attempt 2 after attempt 1 violates schema (< 3 steps)."""
        invalid_short_plan = {
            "contract_name": "SimpleVault",
            "risk_assessment_summary": "Too short",
            "audit_plan": [
                {
                    "step_number": 1,
                    "focus_area": "reentrancy",
                    "target_functions": ["withdraw"],
                    "key_rationale": "Only one step provided.",
                    "recommended_checks": ["Check CEI"],
                }
            ],
        }

        mock_client = MockLLMClient(responses=[invalid_short_plan, self.valid_plan_data])
        agent = PlannerAgent(llm_client=mock_client, max_retries=3)

        result = agent.plan(
            contract_target="SimpleVault",
            metadata=self.sample_metadata,
            ast=self.sample_ast,
        )

        self.assertIsInstance(result, PlannerOutput)
        self.assertEqual(mock_client.call_count, 2)
        self.assertEqual(len(agent.execution_log), 2)
        self.assertEqual(agent.execution_log[0]["status"], "validation_error")
        self.assertEqual(agent.execution_log[1]["status"], "success")

        # Verify second call received the correction feedback
        second_prompt = mock_client.call_history[1]["user_prompt"]
        self.assertIn("CRITICAL CORRECTION REQUIRED", second_prompt)

    def test_retry_recovery_from_malformed_json_string(self):
        """Planner recovers on attempt 2 after attempt 1 returns broken JSON string."""
        broken_json = '{"contract_name": "SimpleVault", "audit_plan": ['

        mock_client = MockLLMClient(responses=[broken_json, self.valid_plan_data])
        agent = PlannerAgent(llm_client=mock_client, max_retries=3)

        result = agent.plan(
            contract_target="SimpleVault",
            metadata=self.sample_metadata,
            ast=self.sample_ast,
        )

        self.assertIsInstance(result, PlannerOutput)
        self.assertEqual(mock_client.call_count, 2)
        self.assertEqual(agent.execution_log[0]["status"], "validation_error")
        self.assertEqual(agent.execution_log[1]["status"], "success")

    def test_retry_recovery_from_transient_client_error(self):
        """Planner handles transient client exceptions and recovers."""
        mock_client = MockLLMClient(responses=[
            LLMAPIError("503 Service Unavailable"),
            self.valid_plan_data,
        ])
        agent = PlannerAgent(llm_client=mock_client, max_retries=3)

        result = agent.plan(
            contract_target="SimpleVault",
            metadata=self.sample_metadata,
            ast=self.sample_ast,
        )

        self.assertIsInstance(result, PlannerOutput)
        self.assertEqual(mock_client.call_count, 2)
        self.assertEqual(agent.execution_log[0]["status"], "client_error")
        self.assertEqual(agent.execution_log[1]["status"], "success")

    def test_max_retries_exhaustion_raises_planning_failed_error(self):
        """Planner raises PlanningFailedError when all attempts fail."""
        invalid_plan = {
            "contract_name": "SimpleVault",
            "risk_assessment_summary": "Incomplete",
            "audit_plan": [],  # 0 steps -> fails
        }

        mock_client = MockLLMClient(responses=[invalid_plan, invalid_plan, invalid_plan])
        agent = PlannerAgent(llm_client=mock_client, max_retries=3)

        with self.assertRaises(PlanningFailedError) as ctx:
            agent.plan(
                contract_target="SimpleVault",
                metadata=self.sample_metadata,
                ast=self.sample_ast,
            )

        self.assertEqual(ctx.exception.attempts, 3)
        self.assertIsNotNone(ctx.exception.last_error)
        self.assertEqual(mock_client.call_count, 3)

    def test_prompt_builder_integration(self):
        """Verify prompt templates are constructed with proper contract context."""
        prompts = create_planner_prompt(self.sample_metadata, self.sample_ast)
        self.assertIn("system", prompts)
        self.assertIn("user", prompts)
        self.assertIn("SimpleVault", prompts["user"])
        self.assertIn("reentrancy-eth", prompts["user"])

    def test_end_to_end_with_sample_contract_file(self):
        """End-to-end integration test running Phase 1 on SimpleVault.sol and planning."""
        contract_path = Path("contracts/SimpleVault.sol")
        if not contract_path.exists():
            self.skipTest("contracts/SimpleVault.sol not found")

        mock_client = MockLLMClient(responses=[self.valid_plan_data])
        agent = PlannerAgent(llm_client=mock_client)

        result = agent.plan(contract_target=contract_path)
        self.assertIsInstance(result, PlannerOutput)
        self.assertEqual(result.contract_name, "SimpleVault")
        self.assertEqual(len(result.audit_plan), 3)

    def test_cli_execution_with_mock_flag(self):
        """Verify CLI main entrypoint executes cleanly with --mock flag."""
        from src.planner.planner_agent import main
        exit_code = main(["--contract", "contracts/SimpleVault.sol", "--mock"])
        self.assertEqual(exit_code, 0)

    def test_custom_model_and_base_url_configuration(self):
        """Verify OpenAILikeClient properly binds custom model and base_url (e.g. DeepSeek)."""
        from src.common.llm_client import OpenAILikeClient
        client = OpenAILikeClient(
            api_key="sk-deepseek-test",
            base_url="https://api.deepseek.com",
            model="deepseek-chat",
        )
        self.assertEqual(client.model, "deepseek-chat")
        self.assertEqual(client.base_url, "https://api.deepseek.com")
        self.assertEqual(client.api_key, "sk-deepseek-test")


if __name__ == "__main__":
    unittest.main()
