"""Predictor agent — ML forecasting, anomaly detection, defect prediction."""

from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from config.settings import settings
from state import AgentState
from tools.ml_tools import forecast_time_series, detect_anomalies, predict_defects
from tools.db_tools import get_db_schema

PREDICTOR_PROMPT = """You are a predictive analytics expert for manufacturing. You have access to:
- forecast_time_series: Predict future values (downtime, defect rates, production volume)
- detect_anomalies: Find unusual patterns in sensor data (temperature, vibration, pressure)
- predict_defects: Train a classifier to predict which conditions cause defects
- get_db_schema: Understand the database structure

Always call get_db_schema first. Select the right ML tool based on the question.
Explain predictions in practical manufacturing terms."""

TOOLS = [forecast_time_series, detect_anomalies, predict_defects, get_db_schema]


def predictor_node(state: AgentState) -> dict:
    """Predictor node: run ML predictions."""
    llm = ChatOpenAI(model=settings.LLM_MODEL, temperature=0).bind_tools(TOOLS)
    messages = [SystemMessage(content=PREDICTOR_PROMPT)] + state["messages"]

    response = llm.invoke(messages)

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
        "messages": [AIMessage(content=response.content, name="predictor")],
        "prediction_result": response.content,
    }
