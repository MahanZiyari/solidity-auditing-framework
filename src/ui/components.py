"""
UI rendering components for Phase 1 static analysis and Phase 2 dynamic planning.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import streamlit as st


def render_contract_input() -> Tuple[str, str]:
    """
    Render contract selection / upload controls and return (contract_name, solidity_source).
    """
    st.subheader("📄 Target Solidity Contract")

    # Sample fixtures
    sample_files: Dict[str, str] = {
        "SimpleVault.sol (Reentrancy Reference)": "contracts/SimpleVault.sol",
    }
    # Check if CVE datasets exist
    cve_dir = Path("datasets/cve")
    if cve_dir.exists():
        for f in list(cve_dir.glob("*.sol"))[:5]:
            sample_files[f"CVE: {f.name}"] = str(f)

    options = ["Upload your own .sol file"] + list(sample_files.keys())
    selected_option = st.selectbox("Choose contract source:", options=options, index=1 if len(options) > 1 else 0)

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
        with st.expander(f"View Solidity Code: `{contract_name}.sol`", expanded=False):
            st.code(source_code, language="solidity", line_numbers=True)

    return contract_name, source_code


def render_phase1_view(metadata: Dict[str, Any], ast: Optional[Dict[str, Any]], unified_payload: Dict[str, Any]) -> None:
    """Render comprehensive Phase 1 static analysis artifacts."""
    st.header("🔬 Phase 1: Deterministic Multi-Extractor Static Analysis")

    audit_subject = unified_payload.get("audit_subject", {})
    slither_status = audit_subject.get("slither_status", "unknown")
    antlr_status = audit_subject.get("antlr_status", "unknown")
    degraded = audit_subject.get("degraded", False)

    # Status indicators
    col_stat1, col_stat2, col_stat3 = st.columns(3)
    with col_stat1:
        st.metric("Slither Analyzer Status", slither_status.upper())
    with col_stat2:
        st.metric("ANTLR AST Parser Status", str(antlr_status).upper())
    with col_stat3:
        st.metric("Pipeline Quality Mode", "DEGRADED (Syntactic only)" if degraded else "FULL (Semantic + Syntactic)")

    # Findings summary
    semantic_facts = unified_payload.get("semantic_facts") or {}
    summary = semantic_facts.get("summary") or {}
    total_findings = summary.get("total_findings", 0)
    high_impact = summary.get("high_impact", 0)
    medium_impact = summary.get("medium_impact", 0)
    low_impact = summary.get("low_informational_impact", 0)

    st.markdown("### 📊 Detection Signals Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Detector Warnings", total_findings)
    c2.metric("High Impact", high_impact, delta="Critical" if high_impact > 0 else None, delta_color="inverse")
    c3.metric("Medium Impact", medium_impact)
    c4.metric("Low / Informational", low_impact)

    # Slither Detector Findings
    findings = semantic_facts.get("detectors_findings") or []
    if findings:
        st.markdown("### ⚠️ Detector Findings")
        for idx, finding in enumerate(findings, start=1):
            impact = finding.get("impact", "Unknown")
            impact_badge = "🔴 High" if impact == "High" else ("🟡 Medium" if impact == "Medium" else "🔵 Low")
            with st.expander(f"{impact_badge} | {finding.get('check')} in `{finding.get('first_element')}`", expanded=(idx == 1)):
                st.write(f"**Description:** {finding.get('description')}")
                st.write(f"**Confidence:** `{finding.get('confidence')}`")
                problem_lines = finding.get("problem_lines") or []
                if problem_lines:
                    st.write(f"**Flagged Lines:** `{problem_lines}`")

    # Function Signals Table
    function_signals = unified_payload.get("function_signals") or []
    if function_signals:
        st.markdown("### 🚦 Function Signals Table (Phase 2 Handoff)")
        st.caption("Functions executing on the deployed contract, tagged with EVM behavioral flags and detector matches.")

        table_rows = []
        for fn in function_signals:
            table_rows.append({
                "Function": fn.get("function"),
                "Visibility": fn.get("visibility"),
                "Flags": ", ".join(fn.get("flags") or []),
                "Writes State": ", ".join(fn.get("state_variables_written") or []),
                "External Calls": ", ".join(fn.get("external_calls") or []),
                "Lines": f"{fn.get('lines', {}).get('start', '?')}-{fn.get('lines', {}).get('end', '?')}" if fn.get("lines") else "N/A",
                "Warnings": fn.get("finding_count", 0),
            })
        df = pd.DataFrame(table_rows)
        st.dataframe(df, use_container_width=True)

    # Raw Artifacts
    with st.expander("📦 Raw Unified Payload JSON", expanded=False):
        st.json(unified_payload)


def render_phase2_view(plan_dict: Dict[str, Any]) -> None:
    """Render Phase 2 Dynamic Audit Plan output."""
    st.header("📋 Phase 2: Dynamic Audit Plan (Planner Agent)")

    contract_name = plan_dict.get("contract_name", "Unknown")
    summary = plan_dict.get("risk_assessment_summary", "")
    audit_plan = plan_dict.get("audit_plan", [])

    st.info(f"**Contract Under Audit:** `{contract_name}`\n\n**Risk Assessment Summary:**\n{summary}")

    st.markdown(f"### 🎯 Focused Audit Schedule ({len(audit_plan)} Steps)")

    for step in audit_plan:
        step_num = step.get("step_number")
        focus = step.get("focus_area", "General")
        targets = step.get("target_functions") or []
        rationale = step.get("key_rationale", "")
        checks = step.get("recommended_checks") or []

        with st.container():
            st.markdown(
                f"""
                <div style="border: 1px solid #444; border-radius: 8px; padding: 16px; margin-bottom: 16px; background-color: rgba(255, 255, 255, 0.03);">
                    <h4 style="margin-top:0;">Step {step_num}: <span style="color: #4CAF50;">{focus.upper()}</span></h4>
                    <p><b>Target Functions:</b> {', '.join([f'<code>{t}</code>' for t in targets]) if targets else '<i>Contract-wide</i>'}</p>
                    <p><b>Key Rationale:</b> {rationale}</p>
                    <p><b>Recommended Verification Checks:</b></p>
                    <ul>
                        {''.join([f'<li>{c}</li>' for c in checks])}
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

    col_json, col_dl = st.columns([3, 1])
    with col_dl:
        st.download_button(
            label="⬇️ Download audit_plan.json",
            data=json.dumps(plan_dict, indent=2),
            file_name=f"{contract_name}_audit_plan.json",
            mime="application/json",
            use_container_width=True,
        )

    with st.expander("Inspect Raw JSON Plan", expanded=False):
        st.json(plan_dict)


def render_pipeline_progress(active_phase: int = 2) -> None:
    """Display visual pipeline architecture status."""
    st.markdown("### 🗺️ Technical Pipeline Navigation")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.info("Phase 1: Static Analysis\n✅ Completed")
    c2.success("Phase 2: Dynamic Planner\n✅ Operational")
    c3.warning("Phase 3: MAF Orchestrator\n⏳ Next Phase")
    c4.metric("Phase 4: RAG Critic", "Upcoming")
    c5.metric("Phase 5: Evaluation", "Upcoming")
