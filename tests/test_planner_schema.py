"""
Unit tests for PlannerOutput schema and validation logic (Task 2.1).
"""
import json
import unittest
from jsonschema import Draft202012Validator

from src.planner.schema import (
    AuditPlanStep,
    PlannerOutput,
    PLANNER_OUTPUT_SCHEMA,
    PlanValidationError,
    validate_planner_output,
)


class TestPlannerSchema(unittest.TestCase):
    """Test suite covering Planner schema constraints and validator."""

    def setUp(self):
        self.valid_plan_dict = {
            "contract_name": "SimpleVault",
            "risk_assessment_summary": (
                "Slither flagged unchecked-transfer and reentrancy signals on withdraw(). "
                "ANTLR outline indicates non-reentrant state update patterns requiring manual review."
            ),
            "audit_plan": [
                {
                    "step_number": 1,
                    "focus_area": "reentrancy",
                    "target_functions": ["withdraw", "emergencyWithdraw"],
                    "key_rationale": "External ETH transfer precedes balance zeroing.",
                    "recommended_checks": [
                        "Check-Effects-Interactions (CEI) invariant",
                        "ReentrancyGuard application",
                    ],
                },
                {
                    "step_number": 2,
                    "focus_area": "access_control",
                    "target_functions": ["emergencyWithdraw", "setOwner"],
                    "key_rationale": "Privileged state modification without onlyOwner modifier.",
                    "recommended_checks": [
                        "Caller authentication checks",
                        "Role-based privilege assignment",
                    ],
                },
                {
                    "step_number": 3,
                    "focus_area": "unchecked_calls",
                    "target_functions": ["sendDividends"],
                    "key_rationale": "Low-level call return value not validated.",
                    "recommended_checks": [
                        "Verify boolean return value of call()",
                        "Revert on unsuccessful call",
                    ],
                },
            ],
        }

    def test_valid_dict_passes_validation(self):
        output = validate_planner_output(self.valid_plan_dict)
        self.assertIsInstance(output, PlannerOutput)
        self.assertEqual(output.contract_name, "SimpleVault")
        self.assertEqual(len(output.audit_plan), 3)
        self.assertEqual(output.audit_plan[0].focus_area, "reentrancy")

    def test_valid_json_string_passes_validation(self):
        json_str = json.dumps(self.valid_plan_dict)
        output = validate_planner_output(json_str)
        self.assertIsInstance(output, PlannerOutput)
        self.assertEqual(output.contract_name, "SimpleVault")

    def test_valid_5_step_plan_passes(self):
        data = dict(self.valid_plan_dict)
        data["audit_plan"] = list(self.valid_plan_dict["audit_plan"])
        data["audit_plan"].extend([
            {
                "step_number": 4,
                "focus_area": "arithmetic",
                "target_functions": ["calculateReward"],
                "key_rationale": "Legacy Solidity version without SafeMath.",
                "recommended_checks": ["Overflow/underflow boundaries"],
            },
            {
                "step_number": 5,
                "focus_area": "time_dependency",
                "target_functions": ["unlockFunds"],
                "key_rationale": "Critical payout condition governed by block.timestamp.",
                "recommended_checks": ["Timestamp drift resilience"],
            },
        ])
        output = validate_planner_output(data)
        self.assertEqual(len(output.audit_plan), 5)

    def test_rejection_when_fewer_than_3_steps(self):
        data = dict(self.valid_plan_dict)
        data["audit_plan"] = self.valid_plan_dict["audit_plan"][:2]  # Only 2 steps
        with self.assertRaises(PlanValidationError) as ctx:
            validate_planner_output(data)
        self.assertIn("audit_plan", str(ctx.exception))

    def test_rejection_when_more_than_5_steps(self):
        data = dict(self.valid_plan_dict)
        data["audit_plan"] = list(self.valid_plan_dict["audit_plan"])
        # Add 3 more steps -> total 6
        for i in range(4, 7):
            data["audit_plan"].append({
                "step_number": i,
                "focus_area": f"area_{i}",
                "target_functions": [f"fn_{i}"],
                "key_rationale": f"rationale {i}",
                "recommended_checks": [f"check {i}"],
            })
        with self.assertRaises(PlanValidationError) as ctx:
            validate_planner_output(data)
        self.assertIn("audit_plan", str(ctx.exception))

    def test_rejection_when_step_number_out_of_range(self):
        data = json.loads(json.dumps(self.valid_plan_dict))
        data["audit_plan"][0]["step_number"] = 0  # Invalid, must be >= 1
        with self.assertRaises(PlanValidationError):
            validate_planner_output(data)

        data["audit_plan"][0]["step_number"] = 6  # Invalid, must be <= 5
        with self.assertRaises(PlanValidationError):
            validate_planner_output(data)

    def test_rejection_when_duplicate_step_numbers(self):
        data = json.loads(json.dumps(self.valid_plan_dict))
        data["audit_plan"][1]["step_number"] = 1  # Duplicate step 1
        with self.assertRaises(PlanValidationError) as ctx:
            validate_planner_output(data)
        self.assertIn("Duplicate step numbers", str(ctx.exception))

    def test_rejection_when_missing_required_field(self):
        data = json.loads(json.dumps(self.valid_plan_dict))
        del data["risk_assessment_summary"]
        with self.assertRaises(PlanValidationError) as ctx:
            validate_planner_output(data)
        self.assertIn("risk_assessment_summary", str(ctx.exception))

    def test_rejection_on_extra_forbidden_fields(self):
        data = json.loads(json.dumps(self.valid_plan_dict))
        data["unauthorized_field"] = "unexpected_data"
        with self.assertRaises(PlanValidationError):
            validate_planner_output(data)

    def test_rejection_on_malformed_json_string(self):
        malformed = '{"contract_name": "SimpleVault", "audit_plan": ['
        with self.assertRaises(PlanValidationError) as ctx:
            validate_planner_output(malformed)
        self.assertIn("Malformed JSON string", str(ctx.exception))

    def test_rejection_on_invalid_input_type(self):
        with self.assertRaises(PlanValidationError) as ctx:
            validate_planner_output(12345)
        self.assertIn("Expected dict or JSON string", str(ctx.exception))

    def test_json_schema_draft_2020_12_validity(self):
        """Ensure the exported JSON Schema itself is valid Draft 2020-12."""
        Draft202012Validator.check_schema(PLANNER_OUTPUT_SCHEMA)
        validator = Draft202012Validator(PLANNER_OUTPUT_SCHEMA)
        self.assertTrue(validator.is_valid(self.valid_plan_dict))


if __name__ == "__main__":
    unittest.main()
