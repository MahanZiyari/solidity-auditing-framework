"""
Phase 3 Multi-Agent Audit Orchestrator powered strictly by Microsoft Agent Framework (MAF).

Implements Tasks 3.1, 3.2, and 3.3 of Technical Execution Directive v2:
- Sequential multi-turn agent workflow built with `agent_framework.Agent` and
  `agent_framework.orchestrations.SequentialBuilder`.
- Shared execution context (`AuditContext`) tracking contract metadata, unified
  Phase 1 payload, Phase 2 audit plan, active step index, and candidate findings.
- Auditor Agent (temperature = 0.7): high-exploration candidate generator focused
  on `problem_lines` and `sends_eth` flags.
- Solidity Programming Expert Agent (temperature = 0.2): EVM & compiler semantics
  cross-examiner checking state-after-call paths, modifiers, and `state_variables_written`.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from agent_framework import (
    Agent,
    BaseChatClient,
    ChatResponse,
    ChatResponseUpdate,
    Message,
)
from agent_framework.orchestrations import SequentialBuilder

from slither_metadata_extractor import build_unified_payload
from src.audit.prompts import (
    AUDITOR_SYSTEM_PROMPT,
    EXPERT_SYSTEM_PROMPT,
    build_auditor_prompt,
    build_expert_prompt,
    build_retry_feedback_prompt,
    chunk_source_by_ast,
    extract_step_static_focus,
)
from src.audit.schema import (
    AuditContext,
    AuditorStepOutput,
    AuditValidationError,
    DialogueTurnRecord,
    ExpertStepOutput,
    Phase3Output,
    validate_auditor_output,
    validate_expert_output,
)
from src.common.llm_client import (
    BaseLLMClient,
    LLMClientError,
    LLMResponseParsingError,
    MockLLMClient,
    OpenAILikeClient,
)
from src.planner.planner_agent import PlannerAgent, _build_default_mock_plan
from src.planner.prompt import load_phase1_payload
from src.planner.schema import PlannerOutput

logger = logging.getLogger("audit_orchestrator")


class AuditOrchestrationError(Exception):
    """Raised when Phase 3 MAF workflow fails to produce schema-valid outputs."""

    def __init__(self, message: str, step_number: Optional[int] = None, last_error: Optional[str] = None):
        super().__init__(message)
        self.step_number = step_number
        self.last_error = last_error


def _format_maf_messages_for_llm(
    messages: Sequence[Message],
    options: Mapping[str, Any],
    *,
    role_label: str,
    step_context_note: Optional[str] = None,
) -> Tuple[str, str]:
    """
    Convert a MAF `list[Message]` conversation chain into `(system_prompt, user_prompt)`.

    Preserves earlier assistant turns (e.g. Auditor's JSON candidates) when the
    workflow advances sequentially to the Solidity Programming Expert.
    """
    system_parts: List[str] = []
    if options.get("instructions"):
        system_parts.append(str(options["instructions"]).strip())

    conversation_blocks: List[str] = []
    for msg in messages:
        role = str(getattr(msg, "role", "user")).lower()
        author = getattr(msg, "author_name", None)
        text = (getattr(msg, "text", None) or "").strip()
        if not text:
            continue
        if role == "system":
            system_parts.append(text)
        elif role == "assistant":
            speaker = author or "PriorAgent"
            conversation_blocks.append(f"### Prior Agent Output ({speaker})\n```json\n{text}\n```")
        else:
            # Skip synthetic continuation filler when richer prior agent blocks already exist
            if text.lower() == "please continue." and conversation_blocks:
                continue
            conversation_blocks.append(text)

    if step_context_note and role_label == "solidity_expert":
        conversation_blocks.append(step_context_note)

    system_prompt = "\n\n".join(system_parts).strip()
    user_prompt = "\n\n".join(conversation_blocks).strip()
    return system_prompt, user_prompt


class LLMClientChatAdapter(BaseChatClient):
    """
    Microsoft Agent Framework `BaseChatClient` adapter backed by `BaseLLMClient`.

    Bridges our unified `OpenAILikeClient` / `MockLLMClient` abstraction into MAF
    `Agent` and `SequentialBuilder` workflows while enforcing:
    - Exact per-agent sampling temperature (0.7 Auditor, 0.2 Expert)
    - Strict JSON object response formatting
    - Schema validation with self-healing retry loop (up to `max_retries`)
    """

    def __init__(
        self,
        llm_client: BaseLLMClient,
        *,
        model_id: str = "gpt-4o",
        role_label: str = "auditor",
        default_temperature: float = 0.2,
        validator: Optional[Callable[[Union[dict[str, Any], str]], Any]] = None,
        max_retries: int = 3,
        step_context_note: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.llm_client = llm_client
        self.model_id = model_id
        self.role_label = role_label
        self.default_temperature = default_temperature
        self.validator = validator
        self.max_retries = max_retries
        self.step_context_note = step_context_note
        self.last_validated_dict: Optional[Dict[str, Any]] = None

    async def _inner_get_response(
        self,
        *,
        messages: Sequence[Message],
        stream: bool,
        options: Mapping[str, Any],
        **kwargs: Any,
    ) -> ChatResponse | Any:
        validated_options = await self._validate_options(options)
        temperature = float(validated_options.get("temperature", self.default_temperature))

        system_prompt, base_user_prompt = _format_maf_messages_for_llm(
            messages,
            validated_options,
            role_label=self.role_label,
            step_context_note=self.step_context_note,
        )

        current_prompt = base_user_prompt
        last_error: Optional[str] = None
        parsed_dict: Optional[Dict[str, Any]] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                raw_json = await asyncio.to_thread(
                    self.llm_client.generate_json,
                    system_prompt,
                    current_prompt,
                    temperature,
                )
                if self.validator is not None:
                    validated_model = self.validator(raw_json)
                    parsed_dict = validated_model.model_dump()
                else:
                    parsed_dict = raw_json
                break
            except (LLMResponseParsingError, AuditValidationError, LLMClientError) as err:
                last_error = str(err)
                logger.warning(
                    "MAF agent '%s' attempt %d/%d failed validation: %s",
                    self.role_label,
                    attempt,
                    self.max_retries,
                    err,
                )
                if attempt < self.max_retries:
                    current_prompt = build_retry_feedback_prompt(base_user_prompt, last_error, attempt)
        else:
            raise AuditOrchestrationError(
                f"Agent '{self.role_label}' failed to return schema-valid JSON after {self.max_retries} attempts.",
                last_error=last_error,
            )

        self.last_validated_dict = parsed_dict
        json_text = json.dumps(parsed_dict, ensure_ascii=False)
        author_name = "Auditor" if self.role_label == "auditor" else "SolidityExpert"

        if stream:
            async def _gen():
                yield ChatResponseUpdate(
                    role="assistant",
                    author_name=author_name,
                    contents=[{"type": "text", "text": json_text}],
                )

            return self._build_response_stream(_gen())

        return ChatResponse(
            messages=[Message("assistant", [json_text], author_name=author_name)],
            model=self.model_id,
        )


def _extract_agent_json_from_outputs(outputs: Sequence[Any], expected_count: int = 2) -> List[Dict[str, Any]]:
    """Extract serialized JSON payloads from MAF SequentialBuilder `WorkflowRunResult.get_outputs()`."""
    extracted: List[Dict[str, Any]] = []
    for item in outputs:
        text = getattr(item, "text", None)
        if not text and isinstance(item, list) and item:
            text = getattr(item[-1], "text", None)
        if text:
            try:
                extracted.append(json.loads(text))
            except json.JSONDecodeError:
                pass
    if len(extracted) < expected_count:
        raise AuditOrchestrationError(
            f"Expected {expected_count} JSON agent outputs from MAF workflow, received {len(extracted)}."
        )
    return extracted


def _merge_step_candidates(
    auditor_out: AuditorStepOutput,
    expert_out: ExpertStepOutput,
) -> List[Dict[str, Any]]:
    """
    Combine Auditor `CandidateVulnerability` items with matching SPE `ExpertAssessment` verdicts.
    """
    assessments_by_id = {a.candidate_id: a for a in expert_out.assessments}
    merged: List[Dict[str, Any]] = []

    for cand in auditor_out.candidates:
        record = cand.model_dump()
        record["category"] = cand.category.value
        record["preliminary_severity"] = cand.preliminary_severity.value

        assessment = assessments_by_id.get(cand.candidate_id)
        if assessment is not None:
            record["expert_verdict"] = assessment.verdict
            record["state_change_after_call"] = assessment.state_change_after_call
            record["modifier_guards_effective"] = assessment.modifier_guards_effective
            record["verified_state_variables_written"] = assessment.verified_state_variables_written
            record["adjusted_severity"] = assessment.adjusted_severity.value
            record["technical_verification"] = assessment.technical_verification
        else:
            record["expert_verdict"] = "needs_review"
            record["state_change_after_call"] = None
            record["modifier_guards_effective"] = None
            record["verified_state_variables_written"] = []
            record["adjusted_severity"] = cand.preliminary_severity.value
            record["technical_verification"] = "No matching SPE assessment returned; flagged for Phase 4 review."

        merged.append(record)

    return merged


class AuditOrchestrator:
    """
    Phase 3 Collaborative Multi-Agent Audit Orchestrator (Microsoft Agent Framework).

    Executes each step of the Phase 2 `audit_plan` sequentially through an MAF
    `SequentialBuilder([auditor_agent, expert_agent])` workflow while updating
    the shared `AuditContext`.
    """

    def __init__(
        self,
        auditor_client: Optional[BaseLLMClient] = None,
        expert_client: Optional[BaseLLMClient] = None,
        *,
        auditor_model: str = "gpt-4o",
        expert_model: str = "gpt-4o",
        auditor_temperature: float = 0.7,
        expert_temperature: float = 0.2,
        max_retries: int = 3,
    ) -> None:
        self.auditor_client = auditor_client or OpenAILikeClient(model=auditor_model)
        self.expert_client = expert_client or OpenAILikeClient(model=expert_model)
        self.auditor_model = auditor_model
        self.expert_model = expert_model
        self.auditor_temperature = auditor_temperature
        self.expert_temperature = expert_temperature
        self.max_retries = max_retries

    async def run_async(
        self,
        contract_name: str,
        source_code: str,
        unified_payload: Dict[str, Any],
        audit_plan: Union[PlannerOutput, Dict[str, Any]],
        *,
        ast: Optional[Dict[str, Any]] = None,
        on_step_complete: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
    ) -> Phase3Output:
        """
        Run the sequential MAF Auditor <-> Solidity Expert workflow across all plan steps.
        """
        plan_dict = audit_plan.model_dump() if isinstance(audit_plan, PlannerOutput) else dict(audit_plan)
        steps: List[Dict[str, Any]] = plan_dict.get("audit_plan") or []

        context = AuditContext(
            contract_name=contract_name,
            source_code=source_code,
            unified_payload=unified_payload,
            audit_plan=plan_dict,
            current_step_index=0,
        )

        any_chunked = False
        total_steps = len(steps)

        for idx, step in enumerate(steps):
            context.current_step_index = idx
            step_number = int(step.get("step_number", idx + 1))
            target_functions = list(step.get("target_functions") or [])

            # Defensive >100 KB AST-boundary source slicing (Directive Section 5)
            numbered_source, was_chunked = chunk_source_by_ast(
                source_code=context.source_code,
                target_functions=target_functions,
                unified_payload=context.unified_payload,
                ast=ast,
            )
            any_chunked = any_chunked or was_chunked

            step_focus = extract_step_static_focus(context.unified_payload, target_functions)

            # Build step prompts
            auditor_prompts = build_auditor_prompt(
                contract_name=context.contract_name,
                step=step,
                numbered_source=numbered_source,
                step_focus=step_focus,
            )

            # Provide static context + source to the Expert in the sequential turn
            expert_context_note = (
                f"### Phase 1 Static Semantics for Verification\n"
                f"```json\n{json.dumps(step_focus, ensure_ascii=False, indent=2)}\n```\n\n"
                f"### Numbered Solidity Source\n"
                f"```solidity\n{numbered_source}\n```\n\n"
                f"Cross-examine every candidate from the Auditor above and return ONLY valid ExpertStepOutput JSON."
            )

            # Wrap clients in MAF BaseChatClient adapters
            auditor_adapter = LLMClientChatAdapter(
                self.auditor_client,
                model_id=self.auditor_model,
                role_label="auditor",
                default_temperature=self.auditor_temperature,
                validator=validate_auditor_output,
                max_retries=self.max_retries,
            )
            expert_adapter = LLMClientChatAdapter(
                self.expert_client,
                model_id=self.expert_model,
                role_label="solidity_expert",
                default_temperature=self.expert_temperature,
                validator=validate_expert_output,
                max_retries=self.max_retries,
                step_context_note=expert_context_note,
            )

            # Instantiate official Microsoft Agent Framework Agents
            auditor_agent = Agent(
                client=auditor_adapter,
                name="Auditor",
                description="High-exploration Solidity security auditor",
                instructions=AUDITOR_SYSTEM_PROMPT.strip(),
                default_options={"temperature": self.auditor_temperature},
            )
            expert_agent = Agent(
                client=expert_adapter,
                name="SolidityExpert",
                description="Solidity compiler and EVM semantics specialist",
                instructions=EXPERT_SYSTEM_PROMPT.strip(),
                default_options={"temperature": self.expert_temperature},
            )

            # Build sequential MAF orchestration workflow
            workflow = SequentialBuilder(
                name=f"AuditStep-{step_number}",
                participants=[auditor_agent, expert_agent],
                output_from="all",
                ensure_trailing_user_turn=True,
            ).build()

            try:
                wf_result = await workflow.run(auditor_prompts["user"])
                raw_outputs = _extract_agent_json_from_outputs(wf_result.get_outputs(), expected_count=2)
                auditor_step = validate_auditor_output(raw_outputs[0])
                expert_step = validate_expert_output(raw_outputs[1])
            except AuditOrchestrationError:
                raise
            except Exception as exc:
                raise AuditOrchestrationError(
                    f"MAF workflow failed on step {step_number}: {exc}",
                    step_number=step_number,
                    last_error=str(exc),
                ) from exc

            # Record dialogue history & merge step findings into AuditContext
            context.dialogue_history.append(
                DialogueTurnRecord(
                    step_number=step_number,
                    agent_role="auditor",
                    model_id=self.auditor_model,
                    temperature=self.auditor_temperature,
                    raw_json=auditor_step.model_dump(),
                )
            )
            context.dialogue_history.append(
                DialogueTurnRecord(
                    step_number=step_number,
                    agent_role="solidity_expert",
                    model_id=self.expert_model,
                    temperature=self.expert_temperature,
                    raw_json=expert_step.model_dump(),
                )
            )

            step_merged = _merge_step_candidates(auditor_step, expert_step)
            context.candidate_findings.extend(step_merged)

            if on_step_complete is not None:
                on_step_complete(
                    idx + 1,
                    total_steps,
                    {
                        "step": step,
                        "auditor": auditor_step.model_dump(),
                        "expert": expert_step.model_dump(),
                        "merged_candidates": step_merged,
                    },
                )

        return Phase3Output(
            contract_name=context.contract_name,
            orchestrator="microsoft_agent_framework",
            auditor_model=self.auditor_model,
            expert_model=self.expert_model,
            total_steps_executed=total_steps,
            candidate_findings=context.candidate_findings,
            dialogue_history=context.dialogue_history,
            chunked_source=any_chunked,
        )

    def run(
        self,
        contract_name: str,
        source_code: str,
        unified_payload: Dict[str, Any],
        audit_plan: Union[PlannerOutput, Dict[str, Any]],
        *,
        ast: Optional[Dict[str, Any]] = None,
        on_step_complete: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
    ) -> Phase3Output:
        """Synchronous wrapper executing the async MAF workflow cleanly."""
        try:
            asyncio.get_running_loop()
            # If already inside an event loop (e.g. notebook/async server), run in dedicated thread
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(
                    asyncio.run,
                    self.run_async(
                        contract_name=contract_name,
                        source_code=source_code,
                        unified_payload=unified_payload,
                        audit_plan=audit_plan,
                        ast=ast,
                        on_step_complete=on_step_complete,
                    ),
                ).result()
        except RuntimeError:
            return asyncio.run(
                self.run_async(
                    contract_name=contract_name,
                    source_code=source_code,
                    unified_payload=unified_payload,
                    audit_plan=audit_plan,
                    ast=ast,
                    on_step_complete=on_step_complete,
                )
            )


def build_default_mock_audit_responses(
    audit_plan: Union[PlannerOutput, Dict[str, Any]],
    unified_payload: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generate deterministic mock Auditor and Solidity Expert response queues aligned to `audit_plan`.

    Used for offline smoke tests (`--mock`) and Streamlit Offline Mock Mode.
    """
    plan_dict = audit_plan.model_dump() if isinstance(audit_plan, PlannerOutput) else dict(audit_plan)
    steps = plan_dict.get("audit_plan") or []

    # Pull state variables and problem lines from Phase 1 if available
    function_signals = {
        str(sig.get("function") or ""): sig
        for sig in ((unified_payload or {}).get("function_signals") or [])
    }

    auditor_responses: List[Dict[str, Any]] = []
    expert_responses: List[Dict[str, Any]] = []

    category_map = {
        "reentrancy": "reentrancy",
        "access_control": "access_control",
        "arithmetic": "arithmetic",
        "unchecked_calls": "unchecked_calls",
        "time_dependency": "time_dependency",
    }

    for idx, step in enumerate(steps, start=1):
        step_num = int(step.get("step_number", idx))
        focus_raw = str(step.get("focus_area", "reentrancy")).lower()
        category = category_map.get(focus_raw, "reentrancy")
        targets = list(step.get("target_functions") or ["fallback"])
        primary_fn = targets[0]

        sig = function_signals.get(primary_fn, {})
        problem_lines: List[int] = []
        for f in sig.get("findings") or []:
            problem_lines.extend(f.get("problem_lines") or [])
        if not problem_lines and isinstance(sig.get("lines"), dict) and sig["lines"].get("start"):
            problem_lines = [int(sig["lines"]["start"])]
        if not problem_lines:
            problem_lines = [14, 17] if category == "reentrancy" else [11]

        written_vars = list(sig.get("state_variables_written") or (["balances"] if category == "reentrancy" else []))
        flags = list(sig.get("flags") or (["sends_eth", "external_call", "writes_state"] if category == "reentrancy" else []))

        cand_id = f"STEP{step_num}-CAND1"
        severity = "High" if category in ("reentrancy", "access_control") else "Medium"

        auditor_responses.append({
            "step_number": step_num,
            "focus_area": focus_raw,
            "candidates": [
                {
                    "candidate_id": cand_id,
                    "step_number": step_num,
                    "function_name": primary_fn,
                    "category": category,
                    "rationale": f"[Mock Auditor] Potential {category} in {primary_fn}() flagged at lines {problem_lines}.",
                    "preliminary_severity": severity,
                    "line_numbers": problem_lines,
                    "evidence_flags": flags,
                }
            ],
            "step_notes": f"Inspected {', '.join(targets)} for {focus_raw}.",
        })

        verdict = "confirmed" if category in ("reentrancy", "unchecked_calls") else "needs_review"
        expert_responses.append({
            "step_number": step_num,
            "assessments": [
                {
                    "candidate_id": cand_id,
                    "verdict": verdict,
                    "state_change_after_call": True if category == "reentrancy" else False,
                    "modifier_guards_effective": False if category in ("reentrancy", "access_control") else None,
                    "verified_state_variables_written": written_vars,
                    "adjusted_severity": severity,
                    "technical_verification": (
                        f"[Mock SPE] Verified {primary_fn}() storage writes {written_vars} against Phase 1 metadata."
                    ),
                }
            ],
            "summary": f"Cross-examined {cand_id} ({verdict}).",
        })

    return auditor_responses, expert_responses


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for Phase 3 MAF multi-agent audit execution."""
    parser = argparse.ArgumentParser(
        description="Phase 3: Execute collaborative multi-agent audit via Microsoft Agent Framework (MAF)."
    )
    parser.add_argument("--contract", required=True, help="Path to target Solidity (.sol) contract.")
    parser.add_argument("--plan", help="Optional path to pre-generated Phase 2 audit_plan.json.")
    parser.add_argument("--phase1-dir", help="Directory for Phase 1 outputs.")
    parser.add_argument("-o", "--output", help="Output path for candidates JSON file.")
    parser.add_argument("--auditor-model", default="gpt-4o", help="Model for Auditor Agent (T=0.7).")
    parser.add_argument("--expert-model", default="gpt-4o", help="Model for Solidity Expert Agent (T=0.2).")
    parser.add_argument("--base-url", help="Custom OpenAI-compatible base URL.")
    parser.add_argument("--api-key", help="API key for live endpoint.")
    parser.add_argument("--max-retries", type=int, default=3, help="Max JSON/schema retries per agent.")
    parser.add_argument("--mock", action="store_true", help="Run offline using MockLLMClient inside MAF.")

    args = parser.parse_args(argv)
    contract_path = Path(args.contract)
    if not contract_path.exists():
        print(f"Error: Contract file does not exist: {contract_path}", file=sys.stderr)
        return 2

    source_code = contract_path.read_text(encoding="utf-8", errors="replace")
    slither_meta, antlr_ast = load_phase1_payload(contract_path, output_dir=args.phase1_dir)
    unified_payload = build_unified_payload(slither_meta, antlr_ast)
    contract_name = (
        (unified_payload.get("audit_subject") or {}).get("primary_contract")
        or contract_path.stem
    )

    # Load or generate Phase 2 plan
    if args.plan:
        plan_data = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    elif args.mock:
        plan_data = _build_default_mock_plan(contract_name)
    else:
        planner = PlannerAgent(
            llm_client=OpenAILikeClient(api_key=args.api_key, base_url=args.base_url, model=args.expert_model)
        )
        plan_data = planner.plan(contract_path, metadata=slither_meta, ast=antlr_ast).model_dump()

    if args.mock:
        aud_resps, exp_resps = build_default_mock_audit_responses(plan_data, unified_payload)
        auditor_client: BaseLLMClient = MockLLMClient(responses=aud_resps)
        expert_client: BaseLLMClient = MockLLMClient(responses=exp_resps)
    else:
        auditor_client = OpenAILikeClient(api_key=args.api_key, base_url=args.base_url, model=args.auditor_model)
        expert_client = OpenAILikeClient(api_key=args.api_key, base_url=args.base_url, model=args.expert_model)

    orchestrator = AuditOrchestrator(
        auditor_client=auditor_client,
        expert_client=expert_client,
        auditor_model=args.auditor_model,
        expert_model=args.expert_model,
        max_retries=args.max_retries,
    )

    try:
        result = orchestrator.run(
            contract_name=contract_name,
            source_code=source_code,
            unified_payload=unified_payload,
            audit_plan=plan_data,
            ast=antlr_ast,
        )
    except AuditOrchestrationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if exc.last_error:
            print(f"Last error: {exc.last_error}", file=sys.stderr)
        return 1

    output_json = json.dumps(result.model_dump(), indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_json, encoding="utf-8")
        print(f"Successfully generated Phase 3 candidates -> {out_path}")
    else:
        print(output_json)

    return 0


if __name__ == "__main__":
    sys.exit(main())
