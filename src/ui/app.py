"""
Streamlit Web Application: Solidity Multi-Agent Security Auditing Framework Studio.

Provides an interactive MVP to drop Solidity contracts, configure model endpoints,
execute Phases 1, 2, and 3 (MAF Sequential Auditor <-> Solidity Expert), and
inspect the structured artifacts of each phase in real time.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

# Ensure project root is on sys.path regardless of working directory or how Streamlit was launched
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from phase1_runner import run_phase1
from slither_metadata_extractor import build_unified_payload
from src.audit.maf_orchestrator import (
    AuditOrchestrationError,
    AuditOrchestrator,
    build_default_mock_audit_responses,
)
from src.common.llm_client import MockLLMClient, OpenAILikeClient
from src.planner.planner_agent import (
    PlannerAgent,
    PlanningFailedError,
    _build_default_mock_plan,
)
from src.ui.components import (
    render_contract_input,
    render_phase1_view,
    render_phase2_view,
    render_phase3_view,
    render_pipeline_progress,
)
from src.ui.settings import (
    init_session_state,
    render_phase_model_selector,
    render_settings_screen,
)

# Page configuration
st.set_page_config(
    page_title="Solidity Auditing Framework Studio",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _execute_phase1(contract_path: Path, contract_name: str) -> bool:
    """Run Phase 1 (Slither + ANTLR) and cache artifacts in session_state."""
    out_dir = Path("phase1_output") / contract_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with st.spinner("Running Phase 1 static analysis (Slither semantic IR + ANTLR AST parser)..."):
        try:
            manifest = run_phase1(contract_path, output_dir=out_dir)
            records = manifest.get("contracts", [])
            if records:
                rec = records[0]
                slither_data = {}
                antlr_data = None
                if rec.get("slither") and rec["slither"].get("output"):
                    slither_file = Path(rec["slither"]["output"])
                    if slither_file.exists():
                        slither_data = json.loads(slither_file.read_text(encoding="utf-8"))
                if rec.get("antlr") and rec["antlr"].get("output"):
                    antlr_file = Path(rec["antlr"]["output"])
                    if antlr_file.exists():
                        antlr_data = json.loads(antlr_file.read_text(encoding="utf-8"))

                unified = build_unified_payload(slither_data, antlr_data)
                st.session_state["phase1_metadata"] = slither_data
                st.session_state["phase1_ast"] = antlr_data
                st.session_state["phase1_payload"] = unified
                st.toast("Phase 1 static analysis completed!", icon=":material/biotech:")
                return True
        except Exception as exc:
            st.error(f"Phase 1 execution error: {exc}")
    return False


def _execute_phase2(contract_path: Path, contract_name: str, selected_model: str) -> bool:
    """Run Phase 2 Dynamic Planner and store the validated plan in session_state."""
    if "phase1_payload" not in st.session_state:
        st.error("Please run Phase 1 first before generating the Phase 2 plan.")
        return False

    with st.spinner(f"Generating Phase 2 dynamic plan with model '{selected_model}'..."):
        try:
            if st.session_state["use_mock"]:
                mock_data = _build_default_mock_plan(contract_name)
                client = MockLLMClient(default_response=mock_data)
            else:
                client = OpenAILikeClient(
                    api_key=st.session_state["api_key"] or None,
                    base_url=st.session_state["base_url"],
                    model=selected_model,
                )

            agent = PlannerAgent(llm_client=client)
            plan_output = agent.plan(
                contract_target=contract_path,
                metadata=st.session_state.get("phase1_metadata"),
                ast=st.session_state.get("phase1_ast"),
            )
            st.session_state["phase2_plan"] = plan_output.model_dump()
            st.toast("Phase 2 dynamic plan generated!", icon=":material/assignment:")
            return True
        except PlanningFailedError as exc:
            st.error(f"Planning failed: {exc}")
            if exc.last_error:
                st.code(exc.last_error)
        except Exception as exc:
            st.error(f"Error during planning: {exc}")
    return False


def _execute_phase3(
    contract_name: str,
    source_code: str,
    auditor_model: str,
    expert_model: str,
) -> bool:
    """Run Phase 3 MAF Sequential Multi-Agent Audit across all plan steps."""
    if "phase1_payload" not in st.session_state:
        st.error("Phase 1 payload is missing. Run Phase 1 first.")
        return False
    if "phase2_plan" not in st.session_state:
        st.error("Phase 2 audit plan is missing. Run Phase 2 first.")
        return False

    unified_payload = st.session_state["phase1_payload"]
    audit_plan = st.session_state["phase2_plan"]
    antlr_ast = st.session_state.get("phase1_ast")

    with st.status(
        f"Running Phase 3 MAF sequential audit (`{auditor_model}` -> `{expert_model}`)...",
        expanded=True,
    ) as status_box:
        try:
            if st.session_state["use_mock"]:
                aud_resps, exp_resps = build_default_mock_audit_responses(audit_plan, unified_payload)
                auditor_client = MockLLMClient(responses=aud_resps)
                expert_client = MockLLMClient(responses=exp_resps)
            else:
                auditor_client = OpenAILikeClient(
                    api_key=st.session_state["api_key"] or None,
                    base_url=st.session_state["base_url"],
                    model=auditor_model,
                )
                expert_client = OpenAILikeClient(
                    api_key=st.session_state["api_key"] or None,
                    base_url=st.session_state["base_url"],
                    model=expert_model,
                )

            orchestrator = AuditOrchestrator(
                auditor_client=auditor_client,
                expert_client=expert_client,
                auditor_model=auditor_model,
                expert_model=expert_model,
            )

            def _on_step(idx: int, total: int, step_bundle: dict) -> None:
                step_info = step_bundle["step"]
                cands = step_bundle["merged_candidates"]
                st.write(
                    f"Step {idx}/{total} (`{step_info.get('focus_area')}`): "
                    f"Auditor proposed {len(cands)} candidate(s); SPE cross-examined."
                )

            phase3_out = orchestrator.run(
                contract_name=contract_name,
                source_code=source_code,
                unified_payload=unified_payload,
                audit_plan=audit_plan,
                ast=antlr_ast,
                on_step_complete=_on_step,
            )
            st.session_state["phase3_result"] = phase3_out.model_dump()
            status_box.update(
                label=f"Phase 3 completed: {len(phase3_out.candidate_findings)} candidate(s) across {phase3_out.total_steps_executed} steps.",
                state="complete",
                expanded=False,
            )
            st.toast("Phase 3 MAF multi-agent audit completed!", icon=":material/smart_toy:")
            return True
        except AuditOrchestrationError as exc:
            status_box.update(label="Phase 3 MAF orchestration failed", state="error")
            st.error(f"Phase 3 failed: {exc}")
            if exc.last_error:
                st.code(exc.last_error)
        except Exception as exc:
            status_box.update(label="Phase 3 execution error", state="error")
            st.error(f"Error during Phase 3 execution: {exc}")
    return False


def main() -> None:
    init_session_state()

    with st.sidebar:
        st.title("Auditing Studio")
        st.caption("Autonomous Multi-Agent Security Pipeline (v2)")

        nav_selection = st.radio(
            "Navigate view:",
            options=["Audit Studio", "Endpoint Settings", "Architecture"],
            index=0,
        )

        st.markdown("---")
        st.markdown("### Active provider")
        st.write(f"**Base URL:** `{st.session_state['base_url']}`")
        st.write(f"**Mode:** {'Offline Mock' if st.session_state['use_mock'] else 'Live API'}")
        st.write(f"**Available models:** {len(st.session_state['discovered_models'])}")

    if nav_selection == "Endpoint Settings":
        render_settings_screen()
        return

    if nav_selection == "Architecture":
        st.header("System vision & 5-phase architecture")
        render_pipeline_progress(3)
        st.markdown(
            """
            This framework addresses the classical dilemma between recall and precision by substituting
            single-pass LLM prompts with a 5-phase deterministic static analysis, dynamic planning,
            and adversarial multi-agent critique workflow:

            1. **Phase 1: Deterministic Multi-Extractor Static Analysis** (Slither IR + ANTLR Parser)
            2. **Phase 2: Dynamic Audit Planning Engine** (Lead Planner Agent, Schema Bounded)
            3. **Phase 3: Collaborative Multi-Agent Execution** (Microsoft Agent Framework: Auditor + Expert)
            4. **Phase 4: Adversarial Critique & Local RAG Calibration** (FAISS OpenSCV Vector Retrieval)
            5. **Phase 5: Synthesis & Evaluation Benchmarking** (Precision, Recall, F1, MRR)
            """
        )
        return

    # --- Main Audit Studio View ---
    st.title("Solidity Multi-Agent Security Auditing Studio")
    st.caption("Upload a smart contract, configure phase models, run Phases 1-3, and inspect structured artifacts.")

    contract_name, source_code = render_contract_input()
    if not source_code:
        st.warning("Please upload a Solidity file or select a sample contract to begin.")
        return

    # Clear stale phase artifacts whenever the active contract source changes
    source_digest = hashlib.sha256(f"{contract_name}:{source_code}".encode("utf-8")).hexdigest()
    if st.session_state.get("active_contract_digest") != source_digest:
        for stale_key in ("phase1_metadata", "phase1_ast", "phase1_payload", "phase2_plan", "phase3_result"):
            st.session_state.pop(stale_key, None)
        st.session_state["active_contract_digest"] = source_digest

    st.markdown("---")
    st.subheader("Model selection & pipeline controls")

    # Model selectors for Phases 2 and 3
    with st.container(border=True):
        c_p2, c_p3a, c_p3e = st.columns(3)
        with c_p2:
            planner_model = render_phase_model_selector(
                phase_title="Phase 2 Planner (T=0.2)",
                phase_key="phase2_model",
            )
        with c_p3a:
            auditor_model = render_phase_model_selector(
                phase_title="Phase 3 Auditor (T=0.7)",
                phase_key="phase3_auditor_model",
            )
        with c_p3e:
            expert_model = render_phase_model_selector(
                phase_title="Phase 3 Solidity Expert (T=0.2)",
                phase_key="phase3_expert_model",
            )

    # Action buttons
    b1, b2, b3, b_all = st.columns(4)
    with b1:
        run_phase1_btn = st.button("Run Phase 1 (Static)", icon=":material/biotech:", width="stretch")
    with b2:
        run_phase2_btn = st.button("Run Phase 2 (Planner)", icon=":material/assignment:", width="stretch")
    with b3:
        run_phase3_btn = st.button("Run Phase 3 (MAF Audit)", icon=":material/smart_toy:", width="stretch")
    with b_all:
        run_all_btn = st.button("Run Phases 1 -> 3", icon=":material/play_arrow:", type="primary", width="stretch")

    temp_dir = Path(tempfile.gettempdir()) / "solidity_audit_ui"
    temp_dir.mkdir(parents=True, exist_ok=True)
    active_contract_path = temp_dir / f"{contract_name}.sol"
    active_contract_path.write_text(source_code, encoding="utf-8")

    # Execution flow: ensure upstream phases are populated when downstream or Run All is triggered
    if run_phase1_btn or run_phase2_btn or run_phase3_btn or run_all_btn:
        if run_phase1_btn or run_all_btn or "phase1_payload" not in st.session_state:
            _execute_phase1(active_contract_path, contract_name)

        if run_phase2_btn or run_all_btn or (run_phase3_btn and "phase2_plan" not in st.session_state):
            _execute_phase2(active_contract_path, contract_name, planner_model)

        if run_phase3_btn or run_all_btn:
            _execute_phase3(contract_name, source_code, auditor_model, expert_model)

    # --- Phase Artifact Visualizer Tabs ---
    st.markdown("---")
    st.subheader("Multi-phase results inspector")

    tab_p1, tab_p2, tab_p3, tab_p4, tab_p5 = st.tabs([
        "Phase 1: Static Facts",
        "Phase 2: Dynamic Plan",
        "Phase 3: MAF Multi-Agent",
        "Phase 4: Adversarial Critic (Upcoming)",
        "Phase 5: Synthesis Report (Upcoming)",
    ])

    with tab_p1:
        if "phase1_payload" in st.session_state:
            render_phase1_view(
                metadata=st.session_state.get("phase1_metadata", {}),
                ast=st.session_state.get("phase1_ast"),
                unified_payload=st.session_state["phase1_payload"],
            )
        else:
            st.info("Click **Run Phase 1 (Static)** above to generate static analysis facts.")

    with tab_p2:
        if "phase2_plan" in st.session_state:
            render_phase2_view(st.session_state["phase2_plan"])
        else:
            st.info("Click **Run Phase 2 (Planner)** above to generate the structured audit plan.")

    with tab_p3:
        if "phase3_result" in st.session_state:
            render_phase3_view(st.session_state["phase3_result"])
        else:
            st.info(
                "Click **Run Phase 3 (MAF Audit)** or **Run Phases 1 -> 3** above to execute the "
                "sequential Microsoft Agent Framework dialogue between Auditor (T=0.7) and Solidity Expert (T=0.2)."
            )

    with tab_p4:
        st.markdown("### Phase 4: Adversarial critique & local knowledge calibration")
        st.caption("FAISS vector retrieval against OpenSCV taxonomy + deterministic critic filter.")
        render_phase_model_selector("Adversarial Critic (T=0.0)", "phase4_critic_model")
        st.write("- Temperature: `0.0` (Zero hallucination tolerance)\n- Offline FAISS OpenSCV embedding lookup")

    with tab_p5:
        st.markdown("### Phase 5: Synthesis & empirical benchmarking")
        st.caption("Final calibrated audit report (`audit_report.json`) and Precision / Recall / F1 / MRR computation.")
        st.write("- Benchmarking against SmartBugs-curated (143 contracts) and CVE benchmark (13 contracts).")


if __name__ == "__main__":
    main()
