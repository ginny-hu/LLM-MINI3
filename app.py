"""
app.py — Streamlit chat interface for MP3 FinTech Agents
Run with: streamlit run app.py
"""

import streamlit as st
from agents import (
    run_single_agent, run_multi_agent,
    MODEL_SMALL, MODEL_LARGE,
)

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="FinTech AI Agent",
    page_icon="🏦",
    layout="wide",
)

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.title("🏦 FinTech AI Agent")
    st.markdown("---")

    agent_choice = st.selectbox(
        "Agent Architecture",
        options=["Single Agent", "Multi-Agent"],
        index=0,
    )

    model_choice = st.selectbox(
        "Model",
        options=["gpt-4o-mini", "gpt-4o"],
        index=0,
    )

    st.markdown("---")

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.display_messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("**Current settings**")
    st.markdown(f"- Architecture: `{agent_choice}`")
    st.markdown(f"- Model: `{model_choice}`")

    st.markdown("---")
    st.markdown(
        "**Tips**\n"
        "- Ask follow-up questions — the agent remembers context\n"
        "- Try: *What is NVDA's P/E?* → *How does that compare to AMD?*\n"
        "- Switch agents anytime to compare responses"
    )

# ── Session state ─────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []          # OpenAI-format history (user/assistant)
if "display_messages" not in st.session_state:
    st.session_state.display_messages = []  # UI display messages with metadata

# ── Main chat area ────────────────────────────────────────────
st.title("🏦 FinTech AI Agent")
st.caption("Ask about stocks, P/E ratios, price performance, news sentiment, and more.")

# Render conversation history
for msg in st.session_state.display_messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(msg["content"])
            if msg.get("metadata"):
                with st.expander("ℹ️ Details", expanded=False):
                    meta = msg["metadata"]
                    st.markdown(f"**Architecture:** `{meta['architecture']}`")
                    st.markdown(f"**Model:** `{meta['model']}`")
                    if meta.get("tools"):
                        st.markdown(f"**Tools called:** `{meta['tools']}`")
                    if meta.get("elapsed"):
                        st.markdown(f"**Time:** {meta['elapsed']}s")
                    if meta.get("confidence"):
                        st.markdown(f"**Avg confidence:** {meta['confidence']}")

# ── Chat input ────────────────────────────────────────────────
if prompt := st.chat_input("Ask a financial question..."):

    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Add to histories
    st.session_state.display_messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Run agent with conversation history for memory
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner(f"Thinking with {agent_choice} ({model_choice})..."):

            # Build history excluding current message (already appended)
            history = st.session_state.messages[:-1]  # all prior turns

            try:
                if agent_choice == "Single Agent":
                    result = run_single_agent(
                        question = prompt,
                        model    = model_choice,
                        verbose  = False,
                        history  = history,
                    )
                    answer = result.answer
                    metadata = {
                        "architecture": "Single Agent",
                        "model"       : model_choice,
                        "tools"       : ", ".join(result.tools_called) or "none",
                        "elapsed"     : None,
                        "confidence"  : None,
                    }

                else:  # Multi-Agent
                    result = run_multi_agent(
                        question = prompt,
                        model    = model_choice,
                        verbose  = False,
                        history  = history,
                    )
                    answer = result["final_answer"]
                    agents = result.get("agent_results", [])
                    all_tools = ", ".join(dict.fromkeys(
                        t for r in agents for t in r.tools_called
                    )) or "none"
                    avg_conf = (
                        f"{sum(r.confidence for r in agents) / len(agents):.0%}"
                        if agents else "n/a"
                    )
                    metadata = {
                        "architecture": f"Multi-Agent ({result.get('architecture', '')})",
                        "model"       : model_choice,
                        "tools"       : all_tools,
                        "elapsed"     : result.get("elapsed_sec"),
                        "confidence"  : avg_conf,
                    }

            except Exception as e:
                answer = f"⚠️ Error: {e}"
                metadata = {
                    "architecture": agent_choice,
                    "model"       : model_choice,
                    "tools"       : "error",
                    "elapsed"     : None,
                    "confidence"  : None,
                }

        st.markdown(answer)
        with st.expander("ℹ️ Details", expanded=False):
            st.markdown(f"**Architecture:** `{metadata['architecture']}`")
            st.markdown(f"**Model:** `{metadata['model']}`")
            st.markdown(f"**Tools called:** `{metadata['tools']}`")
            if metadata.get("elapsed"):
                st.markdown(f"**Time:** {metadata['elapsed']}s")
            if metadata.get("confidence"):
                st.markdown(f"**Avg confidence:** {metadata['confidence']}")

    # Save to histories
    st.session_state.display_messages.append({
        "role"    : "assistant",
        "content" : answer,
        "metadata": metadata,
    })
    st.session_state.messages.append({"role": "assistant", "content": answer})
