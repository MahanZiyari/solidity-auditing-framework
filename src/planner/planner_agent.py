"""
Phase 2 Dynamic Audit Planning Engine.

Ingests Phase 1 static analysis artifacts (Slither + ANTLR) and prompts
an LLM to synthesize a calibrated 3-to-5 step audit plan.
Enforces strict schema validation with up to 3 automatic retries and error feedback.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.common.llm_client import (
    BaseLLMClient,
    LLMClientError,
    LLMResponseParsingError,
    MockLLMClient,
    OpenAILikeClient,
)
from src.planner.prompt import (
    create_planner_prompt,
    create_retry_prompt,
    load_phase1_payload,
)
from src.planner.schema import (
    PlannerOutput,
    PlanValidationError,
    validate_planner_output,
)

logger = logging.getLogger("planner_agent")


class PlanningFailedError(Exception):
    """Raised when the planner agent fails to produce a valid plan after all retries."""

    def __init__(self, message: str, attempts: int, last_error: Optional[str] = None):
        super().__init__(message)
        self.attempts = attempts
        self.last_error = last_error


class PlannerAgent:
    """
    Dynamic Audit Planner Agent.

    Consumes deterministic Phase 1 static analysis artifacts and guides
    an LLM to construct a focused audit schedule.
    """

    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        max_retries: int = 3,
        temperature: float = 0.2,
    ):
        """
        Args:
            llm_client: Instance of BaseLLMClient (defaults to OpenAILikeClient).
            max_retries: Maximum attempts to repair schema/JSON failures (default 3).
            temperature: Sampling temperature pinned to 0.2 as per directive.
        """
        self.llm_client = llm_client or OpenAILikeClient()
        self.max_retries = max_retries
        self.temperature = temperature
        self.execution_log: List[Dict[str, Any]] = []

    def plan(
        self,
        contract_target: Union[str, Path, Dict[str, Any]],
        output_dir: Optional[Union[str, Path]] = None,
        *,
        metadata: Optional[Dict[str, Any]] = None,
        ast: Optional[Dict[str, Any]] = None,
    ) -> PlannerOutput:
        """
        Execute dynamic audit planning for the target contract.

        Args:
            contract_target: Path to contract file, or pre-extracted manifest record.
            output_dir: Optional directory for Phase 1 outputs.
            metadata: Optional pre-loaded Slither metadata dictionary.
            ast: Optional pre-loaded ANTLR AST dictionary.

        Returns:
            PlannerOutput: Validated 3-to-5 step audit plan.

        Raises:
            PlanningFailedError: If valid plan cannot be produced within max_retries.
        """
        self.execution_log.clear()

        # Step 1: Ingest Phase 1 payload
        slither_meta, antlr_ast = load_phase1_payload(
            contract_target,
            output_dir=output_dir,
            metadata=metadata,
            ast=ast,
        )

        # Step 2: Build base prompt
        prompts = create_planner_prompt(slither_meta, antlr_ast)
        system_prompt = prompts["system"]
        current_user_prompt = prompts["user"]
        base_user_prompt = prompts["user"]

        last_error_message: Optional[str] = None

        # Step 3: Generation & retry loop
        for attempt in range(1, self.max_retries + 1):
            log_entry: Dict[str, Any] = {"attempt": attempt, "status": "pending"}
            try:
                # LLM Call
                raw_response = self.llm_client.generate_json(
                    system_prompt=system_prompt,
                    user_prompt=current_user_prompt,
                    temperature=self.temperature,
                )

                # Schema Validation
                validated_plan = validate_planner_output(raw_response)
                log_entry["status"] = "success"
                log_entry["plan"] = validated_plan.model_dump()
                self.execution_log.append(log_entry)
                return validated_plan

            except (LLMResponseParsingError, PlanValidationError) as err:
                last_error_message = str(err)
                log_entry["status"] = "validation_error"
                log_entry["error"] = last_error_message
                self.execution_log.append(log_entry)
                logger.warning("Planner attempt %d/%d failed validation: %s", attempt, self.max_retries, err)

                if attempt < self.max_retries:
                    # Construct corrective prompt with feedback
                    current_user_prompt = create_retry_prompt(
                        original_user_prompt=base_user_prompt,
                        error_message=last_error_message,
                        attempt=attempt,
                    )

            except LLMClientError as err:
                last_error_message = f"LLM client failure: {str(err)}"
                log_entry["status"] = "client_error"
                log_entry["error"] = last_error_message
                self.execution_log.append(log_entry)
                logger.error("Planner attempt %d/%d encountered client error: %s", attempt, self.max_retries, err)

                if attempt < self.max_retries:
                    current_user_prompt = create_retry_prompt(
                        original_user_prompt=base_user_prompt,
                        error_message=last_error_message,
                        attempt=attempt,
                    )

        raise PlanningFailedError(
            f"Planner failed to generate a valid audit plan after {self.max_retries} attempts.",
            attempts=self.max_retries,
            last_error=last_error_message,
        )


def _build_default_mock_plan(contract_name: str = "SimpleVault") -> Dict[str, Any]:
    """Generates a valid fallback mock plan for offline smoke tests."""
    return {
        "contract_name": contract_name,
        "risk_assessment_summary": (
            "Slither identified potential reentrancy in withdraw() and unauthenticated state updates. "
            "ANTLR confirms explicit visibility declarations and function signatures."
        ),
        "audit_plan": [
            {
                "step_number": 1,
                "focus_area": "reentrancy",
                "target_functions": ["withdraw"],
                "key_rationale": "External call sends Ether prior to balance zeroing (violates CEI pattern).",
                "recommended_checks": [
                    "Verify state variable mutation precedes call.value",
                    "Validate nonReentrant mutex guard",
                ],
            },
            {
                "step_number": 2,
                "focus_area": "access_control",
                "target_functions": ["emergencyWithdraw", "setOwner"],
                "key_rationale": "Critical state mutation without msg.sender ownership check.",
                "recommended_checks": [
                    "Ensure caller matches owner variable",
                    "Verify modifier application",
                ],
            },
            {
                "step_number": 3,
                "focus_area": "unchecked_calls",
                "target_functions": ["withdraw"],
                "key_rationale": "Low-level call return value must be checked for success.",
                "recommended_checks": [
                    "Check require(success, 'Transfer failed')",
                ],
            },
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for the planner agent."""
    parser = argparse.ArgumentParser(
        description="Phase 2: Generate dynamic audit plan from Phase 1 static analysis artifacts."
    )
    parser.add_argument(
        "--contract",
        required=True,
        help="Path to the Solidity contract file under audit.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Path to write the resulting audit_plan.json file.",
    )
    parser.add_argument(
        "--phase1-dir",
        help="Directory to store or read Phase 1 outputs (defaults to phase1_output/<contract_name>).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature (default: 0.2).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum retries for JSON/schema repair (default: 3).",
    )
    parser.add_argument(
        "--model",
        help="Target model identifier (e.g. gpt-4o, deepseek-chat, deepseek-coder, claude-3-5-sonnet).",
    )
    parser.add_argument(
        "--base-url",
        help="Custom OpenAI-compatible API base URL (e.g. https://api.deepseek.com or http://localhost:11434/v1).",
    )
    parser.add_argument(
        "--api-key",
        help="API authentication key (defaults to OPENAI_API_KEY environment variable).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with MockLLMClient for offline smoke testing without API keys.",
    )

    args = parser.parse_args(argv)
    contract_path = Path(args.contract)

    if not contract_path.exists():
        print(f"Error: Contract file does not exist: {contract_path}", file=sys.stderr)
        return 2

    if args.mock:
        mock_plan = _build_default_mock_plan(contract_path.stem)
        client: BaseLLMClient = MockLLMClient(default_response=mock_plan)
    else:
        client = OpenAILikeClient(
            api_key=args.api_key,
            base_url=args.base_url,
            model=args.model,
        )

    agent = PlannerAgent(
        llm_client=client,
        max_retries=args.max_retries,
        temperature=args.temperature,
    )

    try:
        plan = agent.plan(
            contract_target=contract_path,
            output_dir=args.phase1_dir,
        )
    except PlanningFailedError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if exc.last_error:
            print(f"Last error: {exc.last_error}", file=sys.stderr)
        return 1

    formatted_json = json.dumps(plan.model_dump(), indent=2)

    if args.output:
        out_file = Path(args.output)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(formatted_json, encoding="utf-8")
        print(f"Successfully generated audit plan -> {out_file}")
    else:
        print(formatted_json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
