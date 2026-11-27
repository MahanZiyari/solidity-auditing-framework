"""
Phase 1 payload ingestion and prompt formatting for the Phase 2 Planner Agent.

Integrates directly with Phase 1 runner and extractors:
- Ingests Slither metadata and ANTLR AST documents from disk or live extraction.
- Invokes build_planner_prompt() to build {system, user} prompt pairs.
- Generates corrective retry prompts embedding schema validation diagnostics.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from phase1_runner import run_phase1
from slither_metadata_extractor import build_planner_prompt


def load_phase1_payload(
    contract_target: Union[str, Path, Dict[str, Any]],
    output_dir: Optional[Union[str, Path]] = None,
    *,
    metadata: Optional[Dict[str, Any]] = None,
    ast: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Ingest Phase 1 static analysis artifacts.

    Supports three ingestion modes:
    1. Pre-loaded dicts: If both ``metadata`` and ``ast`` are passed directly.
    2. Manifest record dict: If ``contract_target`` is a record from ``manifest.json``.
    3. File path: Path to a Solidity contract or precomputed output directory.

    Returns:
        Tuple[Dict[str, Any], Optional[Dict[str, Any]]]: (slither_metadata, antlr_ast)
    """
    # Mode 1: Pre-loaded dictionaries passed explicitly
    if metadata is not None:
        return metadata, ast

    # Mode 2: A manifest record dictionary
    if isinstance(contract_target, dict) and "contract_file" in contract_target:
        slither_rec = contract_target.get("slither")
        antlr_rec = contract_target.get("antlr")

        slither_data: Dict[str, Any] = {}
        antlr_data: Optional[Dict[str, Any]] = None

        if slither_rec and slither_rec.get("output"):
            p = Path(slither_rec["output"])
            if p.exists():
                slither_data = json.loads(p.read_text(encoding="utf-8"))

        if antlr_rec and antlr_rec.get("output"):
            p = Path(antlr_rec["output"])
            if p.exists():
                antlr_data = json.loads(p.read_text(encoding="utf-8"))

        return slither_data, antlr_data

    # Mode 3: Contract file path (run Phase 1 if outputs not provided)
    target_path = Path(str(contract_target))
    if not target_path.exists():
        raise FileNotFoundError(f"Contract file not found: {target_path}")

    out_dir = Path(output_dir) if output_dir else Path("phase1_output") / target_path.stem
    manifest = run_phase1(target_path, output_dir=out_dir)

    contracts = manifest.get("contracts", [])
    if not contracts:
        raise ValueError(f"Phase 1 produced no contract records for {target_path}")

    first_record = contracts[0]
    return load_phase1_payload(first_record)


def create_planner_prompt(
    metadata: Dict[str, Any],
    ast: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """
    Format the initial system and user prompt pair using Phase 1 outputs.

    Returns:
        Dict[str, str]: {"system": ..., "user": ...}
    """
    return build_planner_prompt(metadata, ast)


def create_retry_prompt(
    original_user_prompt: str,
    error_message: str,
    attempt: int,
) -> str:
    """
    Construct a corrective prompt for retry attempts incorporating validation diagnostics.

    Args:
        original_user_prompt: The base user prompt containing the static analysis payload.
        error_message: Detailed schema validation or JSON decoding error description.
        attempt: The retry attempt index (1-based).

    Returns:
        str: Enriched user prompt instructing the model to resolve the specific error.
    """
    feedback = (
        f"\n\n### CRITICAL CORRECTION REQUIRED (Attempt {attempt}):\n"
        f"Your previous response was rejected due to the following failure:\n"
        f"```\n{error_message}\n```\n\n"
        f"Please correct the JSON output according to the required schema:\n"
        f"- Ensure 'contract_name' and 'risk_assessment_summary' are non-empty strings.\n"
        f"- Ensure 'audit_plan' has between 3 and 5 steps (minItems: 3, maxItems: 5).\n"
        f"- Ensure each step has 'step_number' (1 to 5), 'focus_area', 'target_functions', "
        f"'key_rationale', and 'recommended_checks'.\n"
        f"- Do NOT include markdown code blocks, backticks, or extra prose outside the JSON object.\n"
    )
    return original_user_prompt + feedback
