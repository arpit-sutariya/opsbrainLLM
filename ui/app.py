"""Streamlit frontend for OpsBrain — chat with your manufacturing data."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import plotly.io as pio
from langchain_core.messages import HumanMessage

from graph import app
from tools.db_tools import init_db, load_csv_to_db, get_db_schema

# ──────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="OpsBrain — Manufacturing Analytics",
    page_icon="🏭",
    layout="wide",
)

st.title("🏭 OpsBrain")
st.caption("Multi-Agent AI System for Manufacturing Analytics")

# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Data Source")

    # File upload
    uploaded_file = st.file_uploader("Upload CSV / Excel", type=["csv", "xlsx"])
    if uploaded_file:
        tmp_path = f"/tmp/{uploaded_file.name}"
        with open(tmp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        result = load_csv_to_db(tmp_path)
        st.success(result)

    # Init sample data
    if st.button("🔄 Load Sample Manufacturing Data"):
        init_db()
        st.success("Sample data loaded! 2000 rows of manufacturing data.")

    # Show schema
    if st.button("📋 Show Database Schema"):
        schema = get_db_schema.invoke({})
        st.code(schema)

    st.divider()
    st.header("💡 Example Queries")
    examples = [
        "What is the average defect rate by station?",
        "Show downtime trends over time",
        "Run regression: temperature vs defect_rate",
        "Cluster machines by temperature, vibration, pressure",
        "Predict which factors cause defects",
        "Detect anomalies in sensor data",
        "Forecast downtime for next 30 days",
    ]
    for ex in examples:
        if st.button(ex, key=ex):
            st.session_state["prefill_query"] = ex

# ──────────────────────────────────────────────
# Chat State
# ──────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "agent_state" not in st.session_state:
    st.session_state.agent_state = {
        "messages": [],
        "next_agent": None,
        "query_result": None,
        "statistical_result": None,
        "prediction_result": None,
        "visualization_code": None,
        "uploaded_file_path": None,
        "db_schema": None,
        "error_message": None,
        "retry_count": 0,
    }

# ──────────────────────────────────────────────
# Display Chat History
# ──────────────────────────────────────────────
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("plotly_json"):
            try:
                fig = pio.from_json(msg["plotly_json"])
                st.plotly_chart(fig, use_container_width=True)
            except Exception:
                pass

# ──────────────────────────────────────────────
# Chat Input
# ──────────────────────────────────────────────
prefill = st.session_state.pop("prefill_query", "")
user_input = st.chat_input("Ask about your manufacturing data...") or prefill

if user_input:
    # Display user message
    st.session_state.chat_history.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Run the multi-agent graph
    with st.chat_message("assistant"):
        with st.spinner("🤖 Agents working..."):
            state = st.session_state.agent_state.copy()
            state["messages"] = state["messages"] + [HumanMessage(content=user_input)]

            try:
                # Stream through the graph
                final_state = None
                for step in app.stream(state, {"recursion_limit": 25}):
                    for node_name, node_state in step.items():
                        if node_name != "supervisor":
                            agent_label = node_name.capitalize()
                            st.caption(f"🔧 {agent_label} agent responding...")
                    final_state = step

                # Extract final response
                if final_state:
                    last_state = list(final_state.values())[-1]
                    messages = last_state.get("messages", [])

                    if messages:
                        response_text = messages[-1].content
                    else:
                        response_text = "Analysis complete."

                    st.markdown(response_text)

                    # Render visualization if available
                    viz_json = last_state.get("visualization_code")
                    if viz_json:
                        try:
                            fig = pio.from_json(viz_json)
                            st.plotly_chart(fig, use_container_width=True)
                        except Exception:
                            pass

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response_text,
                        "plotly_json": viz_json,
                    })

                    # Update state for memory
                    st.session_state.agent_state["messages"] = state["messages"] + messages

            except Exception as e:
                error_msg = f"❌ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.chat_history.append({"role": "assistant", "content": error_msg})
