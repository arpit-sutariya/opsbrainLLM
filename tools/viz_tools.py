"""Plotly visualization tools with auto chart type selection."""

import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from langchain_core.tools import tool
from tools.db_tools import get_engine


@tool
def create_bar_chart(data_json: str, x: str, y: str, title: str = "Bar Chart", color: str = None) -> str:
    """Create an interactive Plotly bar chart from JSON data."""
    try:
        data = json.loads(data_json)
        df = pd.DataFrame(data)
        fig = px.bar(df, x=x, y=y, title=title, color=color, template="plotly_white")
        return fig.to_json()
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def create_line_chart(data_json: str, x: str, y: str, title: str = "Line Chart", color: str = None) -> str:
    """Create an interactive Plotly line chart from JSON data."""
    try:
        data = json.loads(data_json)
        df = pd.DataFrame(data)
        fig = px.line(df, x=x, y=y, title=title, color=color, template="plotly_white")
        return fig.to_json()
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def create_scatter_plot(data_json: str, x: str, y: str, title: str = "Scatter Plot", color: str = None) -> str:
    """Create an interactive Plotly scatter plot from JSON data."""
    try:
        data = json.loads(data_json)
        df = pd.DataFrame(data)
        fig = px.scatter(df, x=x, y=y, title=title, color=color,
                         trendline="ols", template="plotly_white")
        return fig.to_json()
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def create_heatmap(data_json: str, title: str = "Correlation Heatmap") -> str:
    """Create a Plotly heatmap from a correlation matrix JSON."""
    try:
        data = json.loads(data_json)
        corr_matrix = data.get("correlation_matrix", data)
        df = pd.DataFrame(corr_matrix)
        fig = px.imshow(df, text_auto=True, title=title, color_continuous_scale="RdBu_r",
                        template="plotly_white", aspect="auto")
        return fig.to_json()
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def create_pie_chart(data_json: str, names: str, values: str, title: str = "Pie Chart") -> str:
    """Create an interactive Plotly pie chart from JSON data."""
    try:
        data = json.loads(data_json)
        df = pd.DataFrame(data)
        fig = px.pie(df, names=names, values=values, title=title, template="plotly_white")
        return fig.to_json()
    except Exception as e:
        return json.dumps({"error": str(e)})


@tool
def auto_visualize(data_json: str, query_description: str) -> str:
    """Automatically choose the best visualization based on the data and query.
    Returns a Plotly figure JSON."""
    try:
        data = json.loads(data_json)
        df = pd.DataFrame(data)

        if len(df.columns) == 0:
            return json.dumps({"error": "Empty dataset"})

        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        date_cols = [c for c in df.columns if "date" in c.lower() or "time" in c.lower()]

        # Time series → Line chart
        if date_cols and numeric_cols:
            fig = px.line(df, x=date_cols[0], y=numeric_cols[0],
                          title=query_description, template="plotly_white")
        # One categorical + one numeric → Bar chart
        elif len(categorical_cols) >= 1 and len(numeric_cols) >= 1:
            if len(df) <= 10:
                fig = px.pie(df, names=categorical_cols[0], values=numeric_cols[0],
                             title=query_description, template="plotly_white")
            else:
                fig = px.bar(df, x=categorical_cols[0], y=numeric_cols[0],
                             title=query_description, template="plotly_white")
        # Two numeric → Scatter
        elif len(numeric_cols) >= 2:
            fig = px.scatter(df, x=numeric_cols[0], y=numeric_cols[1],
                             trendline="ols", title=query_description, template="plotly_white")
        # Fallback → Table
        else:
            fig = go.Figure(data=[go.Table(
                header=dict(values=list(df.columns)),
                cells=dict(values=[df[col] for col in df.columns])
            )])
            fig.update_layout(title=query_description)

        return fig.to_json()
    except Exception as e:
        return json.dumps({"error": str(e)})
