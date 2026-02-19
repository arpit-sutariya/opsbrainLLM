"""Shared state schema for the multi-agent workflow."""

from typing import Annotated, Literal, TypedDict, Optional
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State shared across all agents in the LangGraph workflow."""

    # Conversation messages (auto-appended via add_messages reducer)
    messages: Annotated[list[BaseMessage], add_messages]

    # Routing: which agent should act next
    next_agent: Optional[str]

    # Data context passed between agents
    query_result: Optional[str]          # SQL query results (JSON string)
    statistical_result: Optional[str]    # Stats analysis output
    prediction_result: Optional[str]     # ML prediction output
    visualization_code: Optional[str]    # Plotly figure JSON

    # Metadata
    uploaded_file_path: Optional[str]    # Path to user-uploaded CSV
    db_schema: Optional[str]             # Current database schema description
    error_message: Optional[str]         # Error for retry logic
    retry_count: int                     # Number of retries attempted


# Agent routing options
AGENT_NAMES = ["extractor", "analyzer", "statistician", "predictor", "visualizer"]
ROUTING_OPTIONS = AGENT_NAMES + ["FINISH"]
