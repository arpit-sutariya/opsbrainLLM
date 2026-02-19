"""Supervisor agent — routes user queries to the appropriate sub-agent."""

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from config.settings import settings
from state import AgentState, AGENT_NAMES

SUPERVISOR_PROMPT = """You are OpsBrain's Supervisor Agent — an intelligent router for a manufacturing analytics system.

You manage these specialized agents:
- **extractor**: Ingests and loads data from CSV files, APIs, or databases into the system.
- **analyzer**: Converts natural language to SQL, executes queries, returns tabular results.
- **statistician**: Performs regression, clustering, correlation, and hypothesis testing.
- **predictor**: Runs ML models — defect prediction, anomaly detection, time series forecasting.
- **visualizer**: Creates interactive Plotly charts from data produced by other agents.

ROUTING RULES:
1. For data loading/upload requests → extractor
2. For "show me", "what is", "how many", "list", "average" → analyzer first, then visualizer
3. For "correlate", "regression", "cluster", "test if", "significant" → statistician, then visualizer
4. For "predict", "forecast", "anomaly", "detect", "will" → predictor, then visualizer
5. For "chart", "plot", "graph", "visualize" on existing results → visualizer
6. When analysis is complete and results have been presented → FINISH

Always route to the most specific agent. Chain agents when needed (e.g., analyzer → visualizer).
Respond with ONLY the next agent name or FINISH."""


def create_supervisor(state: AgentState) -> dict:
    """Supervisor node: decides which agent to invoke next."""
    llm = ChatOpenAI(model=settings.LLM_MODEL, temperature=0)

    messages = [SystemMessage(content=SUPERVISOR_PROMPT)] + state["messages"]

    response = llm.invoke(messages)
    next_agent = response.content.strip().lower()

    # Validate routing
    if next_agent not in AGENT_NAMES and next_agent != "finish":
        # Fallback: try to extract agent name from response
        for name in AGENT_NAMES:
            if name in next_agent:
                next_agent = name
                break
        else:
            next_agent = "analyzer"  # Default fallback

    return {"next_agent": next_agent}
