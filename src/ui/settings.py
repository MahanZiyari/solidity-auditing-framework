"""
Configuration, session state management, and dynamic model discovery for the UI.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
import requests
import streamlit as st

# Preset providers with standard base URLs and typical model offerings
PROVIDER_PRESETS: Dict[str, Dict[str, Any]] = {
    "DeepSeek": {
        "base_url": "https://api.deepseek.com",
        "models": ["deepseek-chat", "deepseek-reasoner"],
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "models": ["gpt-4o", "gpt-4o-mini", "o1", "o3-mini", "gpt-4-turbo"],
    },
    "Local Ollama": {
        "base_url": "http://localhost:11434/v1",
        "models": ["deepseek-r1", "llama3.3", "qwen2.5-coder", "mistral"],
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "models": [
            "deepseek/deepseek-r1",
            "openai/gpt-4o",
            "anthropic/claude-3.5-sonnet",
            "meta-llama/llama-3.3-70b-instruct",
        ],
    },
    "Custom Endpoint": {
        "base_url": "",
        "models": ["gpt-4o", "deepseek-chat"],
    },
}


def get_default_models_for_url(base_url: str) -> List[str]:
    """Return fallback model lists matching the given URL signature."""
    lower_url = (base_url or "").lower()
    if "deepseek" in lower_url:
        return PROVIDER_PRESETS["DeepSeek"]["models"]
    if "openrouter" in lower_url:
        return PROVIDER_PRESETS["OpenRouter"]["models"]
    if "localhost" in lower_url or "127.0.0.1" in lower_url or "11434" in lower_url:
        return PROVIDER_PRESETS["Local Ollama"]["models"]
    return PROVIDER_PRESETS["OpenAI"]["models"]


def fetch_models_from_endpoint(
    base_url: str,
    api_key: Optional[str] = None,
    timeout: float = 5.0,
) -> List[str]:
    """
    Attempt to dynamically discover available models from an OpenAI-compatible endpoint.

    Queries GET {base_url}/models (or fallback /api/tags for Ollama).
    """
    clean_url = (base_url or "").strip().rstrip("/")
    if not clean_url:
        return []

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Try standard OpenAI /models endpoint
    try:
        endpoint = f"{clean_url}/models"
        resp = requests.get(endpoint, headers=headers, timeout=timeout)
        if resp.ok:
            data = resp.json()
            if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
                models = [
                    str(item["id"])
                    for item in data["data"]
                    if isinstance(item, dict) and "id" in item
                ]
                if models:
                    return sorted(models)
    except Exception:
        pass

    # Fallback: Try Ollama native /api/tags
    try:
        ollama_endpoint = clean_url.replace("/v1", "") + "/api/tags"
        resp = requests.get(ollama_endpoint, timeout=timeout)
        if resp.ok:
            data = resp.json()
            if isinstance(data, dict) and "models" in data:
                models = [
                    str(m["name"])
                    for m in data["models"]
                    if isinstance(m, dict) and "name" in m
                ]
                if models:
                    return sorted(models)
    except Exception:
        pass

    return get_default_models_for_url(clean_url)


def init_session_state() -> None:
    """Initialize persistent Streamlit session state."""
    if "base_url" not in st.session_state:
        st.session_state["base_url"] = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com")

    if "api_key" not in st.session_state:
        st.session_state["api_key"] = os.getenv("OPENAI_API_KEY", "")

    if "use_mock" not in st.session_state:
        st.session_state["use_mock"] = False

    if "discovered_models" not in st.session_state:
        st.session_state["discovered_models"] = get_default_models_for_url(st.session_state["base_url"])

    # Per-phase model selections
    if "phase2_model" not in st.session_state:
        st.session_state["phase2_model"] = (
            st.session_state["discovered_models"][0]
            if st.session_state["discovered_models"]
            else "deepseek-chat"
        )

    if "phase3_auditor_model" not in st.session_state:
        st.session_state["phase3_auditor_model"] = st.session_state["phase2_model"]

    if "phase3_expert_model" not in st.session_state:
        st.session_state["phase3_expert_model"] = st.session_state["phase2_model"]

    if "phase4_critic_model" not in st.session_state:
        st.session_state["phase4_critic_model"] = st.session_state["phase2_model"]


def render_settings_screen() -> None:
    """Render the full settings management screen."""
    init_session_state()

    st.header("⚙️ LLM & Endpoint Configuration")
    st.caption("Configure the OpenAI-compatible Base URL, API Key, and query available models.")

    # Provider quick-presets
    st.subheader("1. Quick Provider Preset")
    preset_cols = st.columns(len(PROVIDER_PRESETS))
    for idx, (name, config) in enumerate(PROVIDER_PRESETS.items()):
        with preset_cols[idx]:
            if st.button(name, key=f"btn_preset_{name}", width="stretch"):
                if config["base_url"]:
                    st.session_state["base_url"] = config["base_url"]
                st.session_state["discovered_models"] = config["models"]
                if config["models"]:
                    default_m = config["models"][0]
                    st.session_state["phase2_model"] = default_m
                    st.session_state["phase3_auditor_model"] = default_m
                    st.session_state["phase3_expert_model"] = default_m
                    st.session_state["phase4_critic_model"] = default_m
                st.rerun()

    st.markdown("---")
    st.subheader("2. Connection Details")

    col_url, col_key = st.columns([3, 2])
    with col_url:
        new_url = st.text_input(
            "API Base URL",
            value=st.session_state["base_url"],
            help="OpenAI-compatible completions endpoint base URL (e.g. https://api.deepseek.com or http://localhost:11434/v1).",
        )
        st.session_state["base_url"] = new_url.strip()

    with col_key:
        new_key = st.text_input(
            "API Key",
            value=st.session_state["api_key"],
            type="password",
            help="Authorization token or API key. Leave empty for local models (Ollama/vLLM).",
        )
        st.session_state["api_key"] = new_key.strip()

    # Offline Mock Mode Toggle
    st.session_state["use_mock"] = st.checkbox(
        "Enable Offline Mock Mode (Runs without API keys or network calls)",
        value=st.session_state["use_mock"],
        help="Simulates deterministic LLM responses using pre-configured mock fixtures.",
    )

    st.markdown("---")
    st.subheader("3. Model Discovery from Base URL")

    col_fetch, col_status = st.columns([2, 3])
    with col_fetch:
        if st.button("Query endpoint for available models", icon=":material/refresh:", width="stretch"):
            with st.spinner(f"Querying models from {st.session_state['base_url']}..."):
                found_models = fetch_models_from_endpoint(
                    base_url=st.session_state["base_url"],
                    api_key=st.session_state["api_key"] or None,
                )
                if found_models:
                    st.session_state["discovered_models"] = found_models
                    st.success(f"Discovered {len(found_models)} model(s) successfully!")
                else:
                    st.warning("Could not reach endpoint models list. Reverted to default provider models.")

    with col_status:
        st.info(f"Available Models ({len(st.session_state['discovered_models'])}):")
        st.write(", ".join([f"`{m}`" for m in st.session_state["discovered_models"]]))


def render_phase_model_selector(
    phase_title: str,
    phase_key: str,
    default_model: Optional[str] = None,
) -> str:
    """
    Render a dedicated model selector (dropdown/spinner) for any phase requiring an LLM.

    Allows choosing from discovered models or typing a custom model identifier.
    """
    init_session_state()
    models_list = list(st.session_state["discovered_models"])
    if not models_list:
        models_list = ["deepseek-chat", "gpt-4o", "deepseek-r1"]

    target_default = default_model or st.session_state.get(phase_key, models_list[0])
    default_index = models_list.index(target_default) if target_default in models_list else 0

    col_sel, col_custom = st.columns([3, 2])
    with col_sel:
        selected_dropdown = st.selectbox(
            f"Select Model for {phase_title}:",
            options=models_list + ["[Custom Model...]"],
            index=default_index,
            key=f"sel_{phase_key}",
            help=f"Select the LLM model to execute {phase_title} against {st.session_state['base_url']}",
        )

    if selected_dropdown == "[Custom Model...]":
        with col_custom:
            custom_val = st.text_input(
                "Enter Model ID:",
                value="deepseek-chat",
                key=f"custom_{phase_key}",
            )
            final_model = custom_val.strip()
    else:
        final_model = selected_dropdown

    st.session_state[phase_key] = final_model
    return final_model
