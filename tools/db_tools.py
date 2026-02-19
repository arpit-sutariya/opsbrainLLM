"""Database connection, query execution, schema introspection, and data loading tools."""

import json
import pandas as pd
from sqlalchemy import create_engine, text, inspect
from langchain_core.tools import tool
from config.settings import settings

engine = create_engine(settings.DATABASE_URL)


def get_engine():
    return engine


@tool
def execute_sql_query(query: str) -> str:
    """Execute a SQL query and return results as JSON string."""
    try:
        with engine.connect() as conn:
            result = conn.execute(text(query))
            if result.returns_rows:
                rows = result.fetchall()
                columns = list(result.keys())
                data = [dict(zip(columns, row)) for row in rows]
                return json.dumps(data, default=str)
            else:
                conn.commit()
                return json.dumps({"status": "success", "message": "Query executed successfully."})
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def get_db_schema() -> str:
    """Get the database schema including table names, columns, and types."""
    inspector = inspect(engine)
    schema_info = []
    for table_name in inspector.get_table_names():
        columns = inspector.get_columns(table_name)
        col_info = [f"  - {col['name']} ({col['type']})" for col in columns]
        schema_info.append(f"Table: {table_name}\n" + "\n".join(col_info))
    return "\n\n".join(schema_info) if schema_info else "No tables found in database."


@tool
def get_sample_rows(table_name: str, n: int = 5) -> str:
    """Get sample rows from a table to understand the data."""
    try:
        df = pd.read_sql(f"SELECT * FROM {table_name} LIMIT {n}", engine)
        return df.to_string(index=False)
    except Exception as e:
        return f"Error: {str(e)}"


def load_csv_to_db(file_path: str, table_name: str = "manufacturing_data") -> str:
    """Load a CSV file into the database."""
    try:
        df = pd.read_csv(file_path)
        df.to_sql(table_name, engine, if_exists="replace", index=False)
        return f"Loaded {len(df)} rows into table '{table_name}' with columns: {list(df.columns)}"
    except Exception as e:
        return f"Error loading CSV: {str(e)}"


def init_db():
    """Initialize DB with sample manufacturing data."""
    import numpy as np

    np.random.seed(42)
    n = 2000
    machines = [f"M-{i:03d}" for i in range(1, 21)]
    stations = ["Assembly-A", "Assembly-B", "Welding", "Painting", "QC-Inspection", "Packaging"]
    shifts = ["Morning", "Afternoon", "Night"]

    data = {
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="h"),
        "machine_id": np.random.choice(machines, n),
        "station": np.random.choice(stations, n),
        "shift": np.random.choice(shifts, n),
        "temperature": np.round(np.random.normal(75, 10, n), 1),
        "pressure": np.round(np.random.normal(30, 5, n), 1),
        "vibration": np.round(np.random.exponential(2, n), 2),
        "rpm": np.round(np.random.normal(1500, 200, n), 0),
        "downtime_minutes": np.round(np.random.exponential(10, n), 1),
        "units_produced": np.random.poisson(50, n),
    }

    df = pd.DataFrame(data)
    df["defect_flag"] = ((df["temperature"] > 85) | (df["vibration"] > 5)).astype(int)
    df["defect_rate"] = np.round(np.where(df["defect_flag"] == 1,
                                           np.random.uniform(0.05, 0.20, n),
                                           np.random.uniform(0.00, 0.05, n)), 3)

    df.to_sql("manufacturing_data", engine, if_exists="replace", index=False)
    print(f"Initialized DB with {len(df)} rows of manufacturing data.")
    return df


if __name__ == "__main__":
    init_db()
