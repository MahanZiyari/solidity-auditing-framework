"""
Prompt engineering, AST-bounded chunking, and static signal filtering for Phase 3.

Provides deterministic prompt builders for:
1. Auditor Agent (Task 3.2): High-exploration vulnerability candidate generator
   focused on `problem_lines`, `sends_eth` flags, and step-specific target functions.
2. Solidity Programming Expert (SPE) Agent (Task 3.3): EVM & compiler semantics
   specialist verifying state-after-call paths, modifier guards, and
   `state_variables_written`.

Also enforces Directive Section 5 token-budget defense: contracts exceeding 100 KB
are sliced at Phase 1 AST function boundaries rather than truncated blindly.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

SOURCE_SIZE_THRESHOLD_BYTES = 100 * 1024  # 100 KB limit per Directive Section 5


def _format_numbered_lines(lines: List[str], start_line: int = 1) -> str:
    """Prefix each source line with its 1-based line number for unambiguous citation."""
    return "\n".join(f"{start_line + idx:>4}: {line}" for idx, line in enumerate(lines))


def chunk_source_by_ast(
    source_code: str,
    target_functions: List[str],
    unified_payload: Dict[str, Any],
    ast: Optional[Dict[str, Any]] = None,
    *,
    size_threshold_bytes: int = SOURCE_SIZE_THRESHOLD_BYTES,
) -> Tuple[str, bool]:
    """
    Slice Solidity source code along Phase 1 AST function boundaries when size > 100 KB.

    For contracts within the 100 KB threshold, returns the full numbered source code.
    For oversized contracts, extracts contract headers (pragma/imports/state declarations)
    plus the exact line ranges of functions targeted by the current audit plan step.

    Args:
        source_code: Raw Solidity source text.
        target_functions: Function names assigned to the active audit step.
        unified_payload: Merged Slither + ANTLR static payload.
        ast: Optional ANTLR AST document providing fallback line ranges.
        size_threshold_bytes: Byte threshold above which AST chunking activates (default 100 KB).

    Returns:
        Tuple of (formatted_source_text, was_chunked).
    """
    all_lines = source_code.splitlines()
    raw_bytes = len(source_code.encode("utf-8"))

    if raw_bytes <= size_threshold_bytes or not all_lines:
        return _format_numbered_lines(all_lines, start_line=1), False

    # Collect function line ranges from function_signals and ANTLR AST
    ranges: List[Tuple[str, int, int]] = []
    normalized_targets = {fn.split(".")[-1].strip() for fn in target_functions if fn}

    for sig in unified_payload.get("function_signals") or []:
        fn_name = str(sig.get("function") or "")
        short_name = fn_name.split(".")[-1].strip()
        line_info = sig.get("lines") or {}
        if (not normalized_targets or short_name in normalized_targets) and line_info.get("start") and line_info.get("end"):
            ranges.append((fn_name, int(line_info["start"]), int(line_info["end"])))

    if not ranges and ast:
        for contract in ast.get("contracts") or []:
            for fn in contract.get("functions") or []:
                fn_name = str(fn.get("name") or "")
                line_info = fn.get("lines") or {}
                if (not normalized_targets or fn_name in normalized_targets) and line_info.get("start") and line_info.get("end"):
                    ranges.append((f"{contract.get('name', 'Contract')}.{fn_name}", int(line_info["start"]), int(line_info["end"])))

    # Always include contract header (first 40 lines for pragma/imports/state declarations)
    header_end = min(40, len(all_lines))
    chunks: List[str] = [
        f"// [CHUNKED SOURCE: total {raw_bytes} bytes > {size_threshold_bytes} bytes; AST-boundary slices]",
        "// --- Contract Header & Declarations ---",
        _format_numbered_lines(all_lines[:header_end], start_line=1),
    ]

    if not ranges:
        # Fallback: include first 150 lines if no AST ranges matched
        fallback_end = min(150, len(all_lines))
        if fallback_end > header_end:
            chunks.append("// --- Leading Contract Body (AST ranges unavailable) ---")
            chunks.append(_format_numbered_lines(all_lines[header_end:fallback_end], start_line=header_end + 1))
        return "\n\n".join(chunks), True

    # Deduplicate and sort line spans
    seen_spans = set()
    for label, start, end in sorted(ranges, key=lambda r: (r[1], r[2])):
        clamped_start = max(1, start)
        clamped_end = min(len(all_lines), end)
        if clamped_start > clamped_end or (clamped_start, clamped_end) in seen_spans:
            continue
        seen_spans.add((clamped_start, clamped_end))
        snippet = all_lines[clamped_start - 1 : clamped_end]
        chunks.append(f"// --- Function Slice: {label} (lines {clamped_start}-{clamped_end}) ---")
        chunks.append(_format_numbered_lines(snippet, start_line=clamped_start))

    return "\n\n".join(chunks), True


def extract_step_static_focus(
    unified_payload: Dict[str, Any],
    target_functions: List[str],
) -> Dict[str, Any]:
    """
    Build a compact step-focused slice of Phase 1 static signals for agent prompts.

    Highlights `problem_lines`, `sends_eth` flags, `external_calls`,
    `state_variables_written`, and `modifiers` relevant to the step's target functions.
    """
    normalized_targets = {fn.split(".")[-1].strip() for fn in target_functions if fn}
    all_signals = unified_payload.get("function_signals") or []

    matched_signals = [
        sig
        for sig in all_signals
        if not normalized_targets or str(sig.get("function") or "").split(".")[-1].strip() in normalized_targets
    ]
    if not matched_signals:
        matched_signals = all_signals

    eth_senders = [
        sig.get("function")
        for sig in all_signals
        if "sends_eth" in (sig.get("flags") or [])
    ]

    problem_lines_index: Dict[str, List[int]] = {}
    for sig in matched_signals:
        lines: List[int] = []
        for finding in sig.get("findings") or []:
            lines.extend(finding.get("problem_lines") or [])
        if lines:
            problem_lines_index[str(sig.get("function"))] = sorted(set(lines))

    semantic_facts = unified_payload.get("semantic_facts") or {}
    return {
        "audit_subject": unified_payload.get("audit_subject") or {},
        "step_function_signals": matched_signals,
        "sends_eth_functions": eth_senders,
        "flagged_problem_lines": problem_lines_index,
        "state_variables": semantic_facts.get("state_variables") or [],
        "call_graph": semantic_facts.get("call_graph") or [],
        "detector_findings": semantic_facts.get("detectors_findings") or [],
        "syntactic_facts": unified_payload.get("syntactic_facts"),
    }


AUDITOR_SYSTEM_PROMPT = """You are an expert Smart Contract Security Auditor (Phase 3 High-Exploration Agent) operating inside a Microsoft Agent Framework (MAF) multi-agent audit workflow.

### Mandate
Execute the assigned Audit Plan Step carefully against the contract's Phase 1 static analysis signals and numbered Solidity source code.
Pin your focus on:
1. Code lines highlighted in `flagged_problem_lines` / `problem_lines`.
2. Functions carrying the `sends_eth` or `external_call` flags.
3. All 5 mandatory vulnerability classes:
   - `reentrancy` (state updates after external calls, cross-function/cross-contract reentrancy)
   - `access_control` (missing ownership checks, unprotected state modifiers, legacy constructors)
   - `arithmetic` (pre-0.8 overflow/underflow, unchecked blocks)
   - `unchecked_calls` (ignored return booleans from `call`, `delegatecall`, `send`)
   - `time_dependency` (critical logic/payouts/randomness tied to `block.timestamp` / `now`)

### Strict Output Rules
Respond ONLY with a valid JSON object matching this exact schema (no markdown, no backticks, no prose outside JSON):
{
  "step_number": <integer 1..5>,
  "focus_area": "<string>",
  "candidates": [
    {
      "candidate_id": "<STEP{step_number}-CAND{index}>",
      "step_number": <integer 1..5>,
      "function_name": "<string>",
      "category": "<reentrancy|access_control|arithmetic|unchecked_calls|time_dependency>",
      "rationale": "<detailed technical explanation citing lines and static flags>",
      "preliminary_severity": "<High|Medium|Low|Informational>",
      "line_numbers": [<int>],
      "evidence_flags": ["<string>"]
    }
  ],
  "step_notes": "<concise summary>"
}
"""


EXPERT_SYSTEM_PROMPT = """You are an elite Solidity Compiler & EVM Semantics Specialist (Phase 3 Solidity Programming Expert Agent) operating inside a Microsoft Agent Framework (MAF) sequential peer-review workflow.

### Mandate
Cross-examine every `CandidateVulnerability` proposed by the Auditor Agent for the current plan step.
For each candidate, verify using exact Solidity/EVM semantics and Phase 1 metadata:
1. Whether state changes actually occur AFTER external calls (`state_change_after_call`).
2. Whether modifiers (`modifiers` list) or `require` guards effectively prevent unauthorized execution (`modifier_guards_effective`).
3. Whether the claimed state mutations match Phase 1 `state_variables_written` (`verified_state_variables_written`).
4. Whether compiler version semantics (e.g. Solidity >=0.8 checked arithmetic vs. <0.8 unchecked arithmetic) invalidate or confirm the claim.

### Strict Output Rules
Respond ONLY with a valid JSON object matching this exact schema (no markdown, no backticks, no prose outside JSON):
{
  "step_number": <integer 1..5>,
  "assessments": [
    {
      "candidate_id": "<exact candidate_id from Auditor>",
      "verdict": "<confirmed|needs_review|rejected>",
      "state_change_after_call": <true|false|null>,
      "modifier_guards_effective": <true|false|null>,
      "verified_state_variables_written": ["<state_var_name>"],
      "adjusted_severity": "<High|Medium|Low|Informational>",
      "technical_verification": "<rigorous EVM/compiler verification rationale>"
    }
  ],
  "summary": "<step-level semantic review summary>"
}
"""


def build_auditor_prompt(
    contract_name: str,
    step: Dict[str, Any],
    numbered_source: str,
    step_focus: Dict[str, Any],
) -> Dict[str, str]:
    """Construct {system, user} prompt pair for the Auditor Agent on one plan step."""
    user_prompt = (
        f"Execute Audit Plan Step {step.get('step_number')} for contract `{contract_name}`.\n\n"
        f"### Assigned Audit Step\n"
        f"```json\n{json.dumps(step, ensure_ascii=False, indent=2)}\n```\n\n"
        f"### Phase 1 Static Focus (`problem_lines`, `sends_eth`, `function_signals`)\n"
        f"```json\n{json.dumps(step_focus, ensure_ascii=False, indent=2)}\n```\n\n"
        f"### Numbered Solidity Source\n"
        f"```solidity\n{numbered_source}\n```\n\n"
        f"Return ONLY valid JSON conforming to the AuditorStepOutput schema."
    )
    return {"system": AUDITOR_SYSTEM_PROMPT.strip(), "user": user_prompt}


def build_expert_prompt(
    contract_name: str,
    step: Dict[str, Any],
    auditor_output: Dict[str, Any],
    numbered_source: str,
    step_focus: Dict[str, Any],
) -> Dict[str, str]:
    """Construct {system, user} prompt pair for the Solidity Programming Expert (SPE)."""
    user_prompt = (
        f"Cross-examine the Auditor Agent's findings for Step {step.get('step_number')} of `{contract_name}`.\n\n"
        f"### Auditor Candidate Findings\n"
        f"```json\n{json.dumps(auditor_output, ensure_ascii=False, indent=2)}\n```\n\n"
        f"### Phase 1 Static Semantics (`state_variables_written`, `modifiers`, `external_calls`)\n"
        f"```json\n{json.dumps(step_focus, ensure_ascii=False, indent=2)}\n```\n\n"
        f"### Numbered Solidity Source\n"
        f"```solidity\n{numbered_source}\n```\n\n"
        f"Verify every candidate_id in `assessments` and return ONLY valid JSON conforming to ExpertStepOutput."
    )
    return {"system": EXPERT_SYSTEM_PROMPT.strip(), "user": user_prompt}


def build_retry_feedback_prompt(original_prompt: str, error_message: str, attempt: int) -> str:
    """Append schema validation diagnostics to guide JSON self-correction on retry."""
    return (
        f"{original_prompt}\n\n"
        f"### CRITICAL SCHEMA CORRECTION REQUIRED (Retry {attempt})\n"
        f"Your previous response failed JSON/schema validation:\n"
        f"```\n{error_message}\n```\n"
        f"Output ONLY a single valid JSON object matching the exact required fields and enum values. "
        f"Do NOT include markdown fences or explanatory text."
    )
