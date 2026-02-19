"""Statistician agent — performs regression, clustering, hypothesis testing, correlation."""

from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from config.settings import settings
from state import AgentState
from tools.stats_tools import (
    run_linear_regression, run_clustering,
    run_hypothesis_test, compute_correlation_matrix
)
from tools.db_tools import get_db_schema

STATISTICIAN_PROMPT = """You are a statistician for manufacturing analytics. You have access to these tools:
- run_linear_regression: Test relationship between two variables
- run_clustering: Group machines/stations by behavior patterns
- run_hypothesis_test: Test if differences between groups are significant
- compute_correlation_matrix: Find correlated variables
- get_db_schema: Understand the database structure

Always call get_db_schema first to understand available columns. Then select the most appropriate statistical test based on the user's question. Explain results in plain language."""

TOOLS = [run_linear_regression, run_clustering, run_hypothesis_test,
         compute_correlation_matrix, get_db_schema]


def statistician_node(state: AgentState) -> dict:
    """Statistician node: run statistical analysis."""
    llm = ChatOpenAI(model=settings.LLM_MODEL, temperature=0).bind_tools(TOOLS)
    messages = [SystemMessage(content=STATISTICIAN_PROMPT)] + state["messages"]

    response = llm.invoke(messages)

    # Execute tool calls
    while response.tool_calls:
        tool_messages = []
        for tc in response.tool_calls:
            tool_map = {t.name: t for t in TOOLS}
            tool = tool_map.get(tc["name"])
            if tool:
                result = tool.invoke(tc["args"])
            else:
                result = f"Unknown tool: {tc['name']}"

            tool_messages.append({
                "role": "tool",
                "content": str(result),
                "tool_call_id": tc["id"],
            })

        messages = messages + [response] + tool_messages
        response = llm.invoke(messages)

    return {
        "messages": [AIMessage(content=response.content, name="statistician")],
        "statistical_result": response.content,
    }
