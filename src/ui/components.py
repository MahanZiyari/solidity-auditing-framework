"""
UI rendering components for Phase 1, Phase 2, and Phase 3 pipeline views.

Provides native Streamlit visualizers for:
- Solidity contract input and syntax-highlighted source preview
- Phase 1 deterministic static analysis (Slither + ANTLR + `function_signals`)
- Phase 2 dynamic audit plan cards and JSON download
- Phase 3 Microsoft Agent Framework (MAF) multi-agent candidates, EVM cross-examination
  verdicts, and sequential Auditor <-> Solidity Expert dialogue transcript
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import streamlit as st


def render_contract_input() -> Tuple[str, str]:
    """
    Render contract selection / upload controls and return `(contract_name, solidity_source)`.
    """
    st.subheader("Target Solidity contract")

    sample_files: Dict[str, str] = {
        "SimpleVault.sol (Reentrancy Reference)": "contracts/SimpleVault.sol",
    }
    cve_dir = Path("datasets/cve")
    if cve_dir.exists():
        for f in sorted(cve_dir.glob("*.sol"))[:5]:
            sample_files[f"CVE: {f.name}"] = str(f)

    options = ["Upload your own .sol file"] + list(sample_files.keys())
    selected_option = st.selectbox(
        "Choose contract source:",
        options=options,
        index=1 if len(options) > 1 else 0,
        key="contract_source_select",
    )

    contract_name = "CustomContract"
    source_code = ""

    if selected_option == "Upload your own .sol file":
        uploaded_file = st.file_uploader("Upload a Solidity (.sol) contract file", type=["sol"])
        if uploaded_file is not None:
            source_code = uploaded_file.getvalue().decode("utf-8", errors="replace")
            contract_name = Path(uploaded_file.name).stem
    else:
        file_path = Path(sample_files[selected_option])
        if file_path.exists():
            source_code = file_path.read_text(encoding="utf-8")
            contract_name = file_path.stem

    if source_code:
        with st.expander(f"View Solidity code: `{contract_name}.sol`", expanded=False):
            st.code(source_code, language="solidity", line_numbers=True)

    return contract_name, source_code


def render_phase1_view(
    metadata: Dict[str, Any],
    ast: Optional[Dict[str, Any]],
    unified_payload: Dict[str, Any],
) -> None:
    """Render Phase 1 static analysis artifacts (Slither + ANTLR + function_signals)."""
    st.header("Phase 1: Deterministic multi-extractor static analysis")

    audit_subject = unified_payload.get("audit_subject", {})
    slither_status = audit_subject.get("slither_status", "unknown")
    antlr_status = audit_subject.get("antlr_status", "unknown")
    degraded = audit_subject.get("degraded", False)

    col_stat1, col_stat2, col_stat3 = st.columns(3)
    with col_stat1:
        st.metric("Slither analyzer status", slither_status.upper(), border=True)
    with col_stat2:
        st.metric("ANTLR AST parser status", str(antlr_status).upper(), border=True)
    with col_stat3:
        st.metric(
            "Pipeline quality mode",
            "DEGRADED (Syntactic only)" if degraded else "FULL (Semantic + Syntactic)",
            border=True,
        )

    semantic_facts = unified_payload.get("semantic_facts") or {}
    summary = semantic_facts.get("summary") or {}
    total_findings = summary.get("total_findings", 0)
    high_impact = summary.get("high_impact", 0)
    medium_impact = summary.get("medium_impact", 0)
    low_impact = summary.get("low_informational_impact", 0)

    st.markdown("### Detection signals summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total detector warnings", total_findings, border=True)
    c2.metric("High impact", high_impact, border=True)
    c3.metric("Medium impact", medium_impact, border=True)
    c4.metric("Low / informational", low_impact, border=True)

    findings = semantic_facts.get("detectors_findings") or []
    if findings:
        st.markdown("### Detector findings")
        for idx, finding in enumerate(findings, start=1):
            impact = finding.get("impact", "Unknown")
            impact_badge = "High" if impact == "High" else ("Medium" if impact == "Medium" else "Low")
            with st.expander(
                f"[{impact_badge}] {finding.get('check')} in `{finding.get('first_element')}`",
                expanded=(idx == 1),
            ):
                st.write(f"**Description:** {finding.get('description')}")
                st.write(f"**Confidence:** `{finding.get('confidence')}`")
                problem_lines = finding.get("problem_lines") or []
                if problem_lines:
                    st.write(f"**Flagged lines:** `{problem_lines}`")

    function_signals = unified_payload.get("function_signals") or []
    if function_signals:
        st.markdown("### Function signals table (Phase 2 handoff)")
        st.caption("Functions executing on the deployed contract, tagged with EVM behavioral flags and detector matches.")

        table_rows = []
        for fn in function_signals:
            table_rows.append({
                "Function": fn.get("function"),
                "Visibility": fn.get("visibility"),
                "Flags": ", ".join(fn.get("flags") or []),
                "Writes State": ", ".join(fn.get("state_variables_written") or []),
                "External Calls": ", ".join(fn.get("external_calls") or []),
                "Lines": (
                    f"{fn.get('lines', {}).get('start', '?')}-{fn.get('lines', {}).get('end', '?')}"
                    if fn.get("lines")
                    else "N/A"
                ),
                "Warnings": fn.get("finding_count", 0),
            })
        df = pd.DataFrame(table_rows)
        st.dataframe(df, width="stretch")

    with st.expander("Raw unified payload JSON", expanded=False):
        st.json(unified_payload)


def render_phase2_view(plan_dict: Dict[str, Any]) -> None:
    """Render Phase 2 Dynamic Audit Plan output using native Streamlit containers."""
    st.header("Phase 2: Dynamic audit plan (Planner Agent)")

    contract_name = plan_dict.get("contract_name", "Unknown")
    summary = plan_dict.get("risk_assessment_summary", "")
    audit_plan = plan_dict.get("audit_plan", [])

    st.info(
        f"**Contract under audit:** `{contract_name}`\n\n**Risk assessment summary:**\n{summary}",
        icon=":material/assignment:",
    )

    st.markdown(f"### Focused audit schedule ({len(audit_plan)} steps)")

    for step in audit_plan:
        step_num = step.get("step_number")
        focus = step.get("focus_area", "General")
        targets = step.get("target_functions") or []
        rationale = step.get("key_rationale", "")
        checks = step.get("recommended_checks") or []

        with st.container(border=True):
            st.markdown(f"#### Step {step_num}: :green[{focus.upper()}]")
            targets_md = ", ".join(f"`{t}`" for t in targets) if targets else "_Contract-wide_"
            st.markdown(f"**Target functions:** {targets_md}")
            st.markdown(f"**Key rationale:** {rationale}")
            if checks:
                st.markdown("**Recommended verification checks:**")
                for check in checks:
                    st.markdown(f"- {check}")

    st.download_button(
        label="Download audit_plan.json",
        icon=":material/download:",
        data=json.dumps(plan_dict, indent=2),
        file_name=f"{contract_name}_audit_plan.json",
        mime="application/json",
        width="content",
    )

    with st.expander("Inspect raw JSON plan", expanded=False):
        st.json(plan_dict)


def render_phase3_view(phase3_dict: Dict[str, Any]) -> None:
    """
    Render Phase 3 Collaborative Multi-Agent Audit results (MAF Orchestrator).

    Displays:
    - Execution summary metrics (steps executed, confirmed vs. needs_review vs. rejected)
    - Filterable table and detailed cards for every `CandidateVulnerability` with SPE verification
    - Sequential MAF dialogue history (`Auditor (T=0.7)` -> `SolidityExpert (T=0.2)`)
    - Downloadable `candidates.json` artifact for Phase 4 Adversarial Critic
    """
    st.header("Phase 3: Collaborative multi-agent audit (MAF)")

    contract_name = phase3_dict.get("contract_name", "Unknown")
    candidates: List[Dict[str, Any]] = phase3_dict.get("candidate_findings") or []
    dialogue: List[Dict[str, Any]] = phase3_dict.get("dialogue_history") or []
    auditor_model = phase3_dict.get("auditor_model", "unknown")
    expert_model = phase3_dict.get("expert_model", "unknown")
    steps_executed = phase3_dict.get("total_steps_executed", 0)
    chunked = phase3_dict.get("chunked_source", False)

    confirmed_count = sum(1 for c in candidates if c.get("expert_verdict") == "confirmed")
    review_count = sum(1 for c in candidates if c.get("expert_verdict") == "needs_review")
    rejected_count = sum(1 for c in candidates if c.get("expert_verdict") == "rejected")

    st.caption(
        f"Orchestrator: `{phase3_dict.get('orchestrator', 'microsoft_agent_framework')}` | "
        f"Auditor: `{auditor_model}` (T=0.7) | "
        f"Solidity Expert: `{expert_model}` (T=0.2) | "
        f"AST Chunking (>100 KB): `{'Active' if chunked else 'Not needed'}`"
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Plan steps executed", steps_executed, border=True)
    m2.metric("Total candidates", len(candidates), border=True)
    m3.metric("Confirmed by SPE", confirmed_count, border=True)
    m4.metric("Needs review", review_count, border=True)
    m5.metric("Rejected by SPE", rejected_count, border=True)

    if candidates:
        st.markdown("### Candidate vulnerabilities & SPE cross-examination")

        # Filter controls using segmented/pills widgets
        verdict_filter = st.pills(
            "Filter by Solidity Expert verdict:",
            options=["confirmed", "needs_review", "rejected"],
            default=["confirmed", "needs_review", "rejected"],
            selection_mode="multi",
            key="p3_verdict_filter",
        )

        filtered = [
            c for c in candidates
            if not verdict_filter or c.get("expert_verdict") in verdict_filter
        ]

        summary_rows = []
        for c in filtered:
            summary_rows.append({
                "ID": c.get("candidate_id"),
                "Step": c.get("step_number"),
                "Function": c.get("function_name"),
                "Category": c.get("category"),
                "Preliminary": c.get("preliminary_severity"),
                "Adjusted": c.get("adjusted_severity"),
                "SPE Verdict": c.get("expert_verdict"),
                "Lines": ", ".join(str(x) for x in (c.get("line_numbers") or [])),
                "State Written": ", ".join(c.get("verified_state_variables_written") or []),
            })
        if summary_rows:
            st.dataframe(pd.DataFrame(summary_rows), width="stretch")

        for cand in filtered:
            verdict = cand.get("expert_verdict", "needs_review")
            verdict_color = "green" if verdict == "confirmed" else ("orange" if verdict == "needs_review" else "red")
            sev = cand.get("adjusted_severity", cand.get("preliminary_severity", "Medium"))
            with st.container(border=True):
                st.markdown(
                    f"#### `{cand.get('candidate_id')}` — `{cand.get('function_name')}()` "
                    f"| `{cand.get('category')}` | Severity: **{sev}** | SPE: :{verdict_color}[{verdict.upper()}]"
                )
                c_left, c_right = st.columns(2)
                with c_left:
                    st.markdown("**Auditor (T=0.7) rationale:**")
                    st.write(cand.get("rationale", ""))
                    if cand.get("line_numbers"):
                        st.markdown(f"**Lines:** `{cand.get('line_numbers')}`")
                    if cand.get("evidence_flags"):
                        st.markdown(f"**Static flags:** `{cand.get('evidence_flags')}`")
                with c_right:
                    st.markdown("**Solidity Expert (T=0.2) semantic verification:**")
                    st.write(cand.get("technical_verification", ""))
                    st.markdown(
                        f"**State change after call:** `{cand.get('state_change_after_call')}` | "
                        f"**Modifiers effective:** `{cand.get('modifier_guards_effective')}`"
                    )
                    if cand.get("verified_state_variables_written"):
                        st.markdown(
                            f"**Verified `state_variables_written`:** `{cand.get('verified_state_variables_written')}`"
                        )
    else:
        st.info("No vulnerability candidates were raised across the executed steps.")

    if dialogue:
        st.markdown("### MAF sequential dialogue transcript")
        with st.expander("View Auditor -> Solidity Expert sequential turns", expanded=False):
            for turn in dialogue:
                role = turn.get("agent_role", "agent")
                step_num = turn.get("step_number")
                temp = turn.get("temperature")
                model_id = turn.get("model_id")
                avatar = ":material/policy:" if role == "auditor" else ":material/verified_user:"
                role_label = "Auditor Agent" if role == "auditor" else "Solidity Programming Expert"
                with st.chat_message("assistant", avatar=avatar):
                    st.markdown(f"**Step {step_num} — {role_label}** (`{model_id}`, T=`{temp}`)")
                    st.json(turn.get("raw_json", {}))

    st.download_button(
        label="Download Phase 3 candidates.json",
        icon=":material/download:",
        data=json.dumps(phase3_dict, indent=2),
        file_name=f"{contract_name}_phase3_candidates.json",
        mime="application/json",
        width="content",
    )

    with st.expander("Inspect raw Phase 3 JSON output", expanded=False):
        st.json(phase3_dict)


def render_pipeline_progress(active_phase: int = 3) -> None:
    """Display visual pipeline architecture status across all 5 phases."""
    st.markdown("### Technical pipeline status")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.success("Phase 1: Static Analysis\nCompleted", icon=":material/check_circle:")
    c2.success("Phase 2: Dynamic Planner\nOperational", icon=":material/check_circle:")
    c3.success("Phase 3: MAF Multi-Agent\nOperational", icon=":material/check_circle:")
    c4.info("Phase 4: RAG Critic\nNext Phase", icon=":material/schedule:")
    c5.info("Phase 5: Evaluation\nUpcoming", icon=":material/schedule:")
