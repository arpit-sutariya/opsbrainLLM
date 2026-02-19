"""Visualizer agent — auto-generates interactive Plotly charts from agent outputs."""

from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from config.settings import settings
from state import AgentState
from tools.viz_tools import (
    create_bar_chart, create_line_chart, create_scatter_plot,
    create_heatmap, create_pie_chart, auto_visualize
)

VISUALIZER_PROMPT = """You are a data visualization expert. Create the most appropriate chart based on the data and context provided.

Available tools:
- auto_visualize: Automatically picks the best chart type (USE THIS BY DEFAULT)
- create_bar_chart: For categorical comparisons
- create_line_chart: For time series / trends
- create_scatter_plot: For correlations between two numeric variables
- create_heatmap: For correlation matrices
- create_pie_chart: For proportional breakdowns (< 10 categories)

Use auto_visualize unless the user specifically requests a chart type.
Pass the data as a JSON string and include a descriptive title."""

TOOLS = [auto_visualize, create_bar_chart, create_line_chart,
         create_scatter_plot, create_heatmap, create_pie_chart]


def visualizer_node(state: AgentState) -> dict:
    """Visualizer node: create interactive charts."""
    llm = ChatOpenAI(model=settings.LLM_MODEL, temperature=0).bind_tools(TOOLS)
    messages = [SystemMessage(content=VISUALIZER_PROMPT)] + state["messages"]

    response = llm.invoke(messages)
    viz_json = None

    while response.tool_calls:
        tool_messages = []
        for tc in response.tool_calls:
            tool_map = {t.name: t for t in TOOLS}
            tool = tool_map.get(tc["name"])
            if tool:
                result = tool.invoke(tc["args"])
                viz_json = result  # Capture last visualization
            else:
                result = f"Unknown tool: {tc['name']}"

            tool_messages.append({
                "role": "tool",
                "content": str(result)[:2000],  # Truncate large Plotly JSON
                "tool_call_id": tc["id"],
            })

        messages = messages + [response] + tool_messages
        response = llm.invoke(messages)

    return {
        "messages": [AIMessage(content=response.content, name="visualizer")],
        "visualization_code": viz_json,
    }
