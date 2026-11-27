"""
Streamlit Web Application: Solidity Multi-Agent Security Auditing Framework Studio.

Provides an interactive MVP to drop Solidity contracts, configure model endpoints,
and inspect the artifacts of each technical phase in real time.
"""
from __future__ import annotations

import json
import os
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
from src.common.llm_client import MockLLMClient, OpenAILikeClient
from src.planner.planner_agent import PlannerAgent, PlanningFailedError, _build_default_mock_plan
from src.ui.components import (
    render_contract_input,
    render_phase1_view,
    render_phase2_view,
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
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    init_session_state()

    # Sidebar Navigation
    with st.sidebar:
        st.title("🛡️ Auditing Studio")
        st.caption("Autonomous Multi-Agent Security Pipeline (v2)")

        nav_selection = st.radio(
            "Navigate View:",
            options=["🚀 Audit Studio", "⚙️ Endpoint Settings", "📖 Architecture"],
            index=0,
        )

        st.markdown("---")
        st.markdown("### 🔌 Active Provider")
        st.write(f"**Base URL:** `{st.session_state['base_url']}`")
        st.write(f"**Mode:** {'🔴 Offline Mock' if st.session_state['use_mock'] else '🟢 Live API'}")
        st.write(f"**Available Models:** {len(st.session_state['discovered_models'])}")

    if nav_selection == "⚙️ Endpoint Settings":
        render_settings_screen()
        return

    if nav_selection == "📖 Architecture":
        st.header("📖 System Vision & 5-Phase Architecture")
        render_pipeline_progress(2)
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
    st.title("🛡️ Solidity Multi-Agent Security Auditing Studio")
    st.caption("Upload a smart contract, run static extraction, plan the audit, and inspect artifacts.")

    # Top Contract Input
    contract_name, source_code = render_contract_input()
    if not source_code:
        st.warning("Please upload a Solidity file or select a sample contract to begin.")
        return

    st.markdown("---")
    st.subheader("⚡ Execution & Model Configuration")

    col_model, col_run1, col_run2 = st.columns([3, 2, 2])

    with col_model:
        # User requirement 3: spinner/dropdown selector for every phase that needs a model
        selected_model = render_phase_model_selector(
            phase_title="Phase 2 Planner",
            phase_key="phase2_model",
        )

    with col_run1:
        st.write("") # spacing
        st.write("")
        run_phase1_btn = st.button("▶️ Run Phase 1 (Static Analysis)", use_container_width=True)

    with col_run2:
        st.write("") # spacing
        st.write("")
        run_phase2_btn = st.button("▶️ Run Phase 2 (Planner Agent)", use_container_width=True)

    # Temporary directory to save source code if custom
    temp_dir = Path(tempfile.gettempdir()) / "solidity_audit_ui"
    temp_dir.mkdir(parents=True, exist_ok=True)
    active_contract_path = temp_dir / f"{contract_name}.sol"
    active_contract_path.write_text(source_code, encoding="utf-8")

    # Execution Handlers
    if run_phase1_btn or run_phase2_btn:
        out_dir = Path("phase1_output") / contract_name
        out_dir.mkdir(parents=True, exist_ok=True)

        # Run Phase 1
        with st.spinner("Running Phase 1 Static Analysis (Slither semantic IR + ANTLR AST parser)..."):
            try:
                manifest = run_phase1(active_contract_path, output_dir=out_dir)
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
                    st.toast("Phase 1 Static Analysis Completed!", icon="🔬")
            except Exception as exc:
                st.error(f"Phase 1 execution error: {str(exc)}")

        # Run Phase 2 if requested
        if run_phase2_btn:
            if "phase1_payload" not in st.session_state:
                st.error("Please run Phase 1 first before generating the Phase 2 plan.")
            else:
                with st.spinner(f"Generating Phase 2 Dynamic Plan with model '{selected_model}'..."):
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
                            contract_target=active_contract_path,
                            metadata=st.session_state.get("phase1_metadata"),
                            ast=st.session_state.get("phase1_ast"),
                        )
                        st.session_state["phase2_plan"] = plan_output.model_dump()
                        st.toast("Phase 2 Dynamic Plan Generated!", icon="📋")
                    except PlanningFailedError as exc:
                        st.error(f"Planning failed: {exc}")
                        if exc.last_error:
                            st.code(exc.last_error)
                    except Exception as exc:
                        st.error(f"Error during planning: {str(exc)}")

    # --- Phase Artifact Visualizer Tabs ---
    st.markdown("---")
    st.subheader("📊 Multi-Phase Results Inspector")

    tab_p1, tab_p2, tab_p3, tab_p4, tab_p5 = st.tabs([
        "🔬 Phase 1: Static Facts",
        "📋 Phase 2: Dynamic Plan",
        "🤖 Phase 3: MAF Multi-Agent (Upcoming)",
        "🛡️ Phase 4: Adversarial Critic (Upcoming)",
        "📈 Phase 5: Synthesis Report (Upcoming)",
    ])

    with tab_p1:
        if "phase1_payload" in st.session_state:
            render_phase1_view(
                metadata=st.session_state.get("phase1_metadata", {}),
                ast=st.session_state.get("phase1_ast"),
                unified_payload=st.session_state["phase1_payload"],
            )
        else:
            st.info("Click **'▶️ Run Phase 1'** above to generate static analysis facts.")

    with tab_p2:
        if "phase2_plan" in st.session_state:
            render_phase2_view(st.session_state["phase2_plan"])
        else:
            st.info("Click **'▶️ Run Phase 2'** above to generate the structured audit plan.")

    with tab_p3:
        st.markdown("### 🤖 Phase 3: Collaborative Multi-Agent Execution (MAF)")
        st.caption("Sequential multi-turn dialogue between Auditor Agent and Solidity Programming Expert (SPE).")
        c_auditor, c_expert = st.columns(2)
        with c_auditor:
            st.markdown("#### 🕵️ Auditor Agent (High Exploration)")
            render_phase_model_selector("Auditor Agent", "phase3_auditor_model")
            st.write("• Temperature: `0.7`\n• Pinpoint problem lines & Eth senders")
        with c_expert:
            st.markdown("#### 🧑‍💻 Solidity Programming Expert")
            render_phase_model_selector("Solidity Expert", "phase3_expert_model")
            st.write("• Temperature: `0.2`\n• Semantic validation & storage invariants")
        st.info("Phase 3 will consume the active Phase 2 Plan step-by-step.")

    with tab_p4:
        st.markdown("### 🛡️ Phase 4: Adversarial Critique & Local Knowledge Calibration")
        st.caption("FAISS vector retrieval against OpenSCV taxonomy + deterministic critic filter.")
        render_phase_model_selector("Adversarial Critic", "phase4_critic_model")
        st.write("• Temperature: `0.0` (Zero hallucination tolerance)\n• Offline FAISS OpenSCV embedding lookup")

    with tab_p5:
        st.markdown("### 📈 Phase 5: Synthesis & Empirical Benchmarking")
        st.caption("Final calibrated audit report (`audit_report.json`) and Precision / Recall / F1 / MRR computation.")
        st.write("• Benchmarking against SmartBugs-curated (143 contracts) and CVE benchmark (13 contracts).")


if __name__ == "__main__":
    main()
