"""Analyzer agent — converts natural language to SQL, executes, validates, retries."""

from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from config.settings import settings
from state import AgentState
from tools.db_tools import execute_sql_query, get_db_schema, get_sample_rows

ANALYZER_PROMPT = """You are a SQL expert for manufacturing analytics. You have access to a database with production data.

Your job:
1. First call get_db_schema to understand the tables.
2. If needed, call get_sample_rows to see example data.
3. Generate and execute a SQL query using execute_sql_query to answer the user's question.
4. If the query fails, analyze the error and retry with a corrected query (max 3 retries).
5. Return the results clearly.

IMPORTANT:
- Always use get_db_schema first before writing any SQL.
- Use proper column names from the schema.
- Return results as a clear summary with the raw data."""

TOOLS = [execute_sql_query, get_db_schema, get_sample_rows]


def create_analyzer_agent():
    """Create the analyzer agent with SQL tools."""
    llm = ChatOpenAI(model=settings.LLM_MODEL, temperature=0)
    return llm.bind_tools(TOOLS)


def analyzer_node(state: AgentState) -> dict:
    """Analyzer agent node: NL → SQL → Execute → Return results."""
    llm = create_analyzer_agent()
    messages = [SystemMessage(content=ANALYZER_PROMPT)] + state["messages"]

    max_retries = 3
    retry_count = state.get("retry_count", 0)

    response = llm.invoke(messages)

    # Handle tool calls iteratively
    while response.tool_calls and retry_count < max_retries:
        tool_messages = []
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            # Execute the appropriate tool
            if tool_name == "execute_sql_query":
                result = execute_sql_query.invoke(tool_args)
            elif tool_name == "get_db_schema":
                result = get_db_schema.invoke(tool_args)
            elif tool_name == "get_sample_rows":
                result = get_sample_rows.invoke(tool_args)
            else:
                result = f"Unknown tool: {tool_name}"

            tool_messages.append({
                "role": "tool",
                "content": str(result),
                "tool_call_id": tool_call["id"],
            })

            # Check for SQL errors and trigger retry
            if "error" in str(result).lower() and tool_name == "execute_sql_query":
                retry_count += 1

        messages = messages + [response] + tool_messages
        response = llm.invoke(messages)

    return {
        "messages": [AIMessage(content=response.content, name="analyzer")],
        "query_result": response.content,
        "retry_count": retry_count,
    }
