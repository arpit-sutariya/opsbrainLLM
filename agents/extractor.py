"""Extractor agent — ingests data from CSV, Excel, or APIs into the database."""

from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI
from config.settings import settings
from state import AgentState
from tools.db_tools import load_csv_to_db, get_db_schema

EXTRACTOR_PROMPT = """You are a data ingestion specialist. Your job is to:
1. Load user-provided CSV/Excel files into the database.
2. Confirm the schema and row count after loading.
3. Provide a brief summary of the data loaded.

If no file is provided, check if data already exists using get_db_schema."""


def extractor_node(state: AgentState) -> dict:
    """Extractor node: load data into the database."""
    file_path = state.get("uploaded_file_path")

    if file_path:
        result = load_csv_to_db(file_path)
        schema = get_db_schema.invoke({})
        content = f"Data loaded successfully.\n{result}\n\nCurrent schema:\n{schema}"
    else:
        schema = get_db_schema.invoke({})
        if "No tables found" in schema:
            content = "No data loaded yet. Please upload a CSV file or I can initialize sample manufacturing data."
        else:
            content = f"Database already contains data.\n\nCurrent schema:\n{schema}"

    return {
        "messages": [AIMessage(content=content, name="extractor")],
        "db_schema": schema,
    }
