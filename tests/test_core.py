"""Tests for OpsBrain core tools and agents."""

import json
import pytest
import pandas as pd
import numpy as np


# ─── Database Tools Tests ───
class TestDBTools:

    def test_init_db_creates_data(self):
        from tools.db_tools import init_db, get_engine
        df = init_db()
        assert len(df) == 2000
        assert "machine_id" in df.columns
        assert "defect_rate" in df.columns
        assert "temperature" in df.columns

    def test_execute_sql_query(self):
        from tools.db_tools import execute_sql_query, init_db
        init_db()
        result = execute_sql_query.invoke({"query": "SELECT COUNT(*) as cnt FROM manufacturing_data"})
        data = json.loads(result)
        assert data[0]["cnt"] == 2000

    def test_get_db_schema(self):
        from tools.db_tools import get_db_schema, init_db
        init_db()
        schema = get_db_schema.invoke({})
        assert "manufacturing_data" in schema
        assert "temperature" in schema

    def test_execute_invalid_query_returns_error(self):
        from tools.db_tools import execute_sql_query, init_db
        init_db()
        result = execute_sql_query.invoke({"query": "SELECT * FROM nonexistent_table"})
        data = json.loads(result)
        assert "error" in data


# ─── Statistical Tools Tests ───
class TestStatsTools:

    def test_linear_regression(self):
        from tools.db_tools import init_db
        from tools.stats_tools import run_linear_regression
        init_db()
        result = run_linear_regression.invoke({
            "table": "manufacturing_data",
            "x_col": "temperature",
            "y_col": "defect_rate"
        })
        data = json.loads(result)
        assert "slope" in data
        assert "r_squared" in data
        assert "p_value" in data

    def test_clustering(self):
        from tools.db_tools import init_db
        from tools.stats_tools import run_clustering
        init_db()
        result = run_clustering.invoke({
            "table": "manufacturing_data",
            "feature_columns": "temperature, vibration, pressure",
            "n_clusters": 3
        })
        data = json.loads(result)
        assert data["n_clusters"] == 3
        assert "cluster_sizes" in data

    def test_hypothesis_test(self):
        from tools.db_tools import init_db
        from tools.stats_tools import run_hypothesis_test
        init_db()
        result = run_hypothesis_test.invoke({
            "table": "manufacturing_data",
            "column": "defect_rate",
            "group_column": "shift"
        })
        data = json.loads(result)
        assert "test" in data
        assert "p_value" in data

    def test_correlation_matrix(self):
        from tools.db_tools import init_db
        from tools.stats_tools import compute_correlation_matrix
        init_db()
        result = compute_correlation_matrix.invoke({
            "table": "manufacturing_data",
            "columns": "temperature, vibration, pressure, defect_rate"
        })
        data = json.loads(result)
        assert "correlation_matrix" in data


# ─── ML Tools Tests ───
class TestMLTools:

    def test_predict_defects(self):
        from tools.db_tools import init_db
        from tools.ml_tools import predict_defects
        init_db()
        result = predict_defects.invoke({
            "table": "manufacturing_data",
            "feature_columns": "temperature, vibration, pressure, rpm",
            "target_column": "defect_flag"
        })
        data = json.loads(result)
        assert "cv_f1_mean" in data
        assert "feature_importances" in data

    def test_detect_anomalies(self):
        from tools.db_tools import init_db
        from tools.ml_tools import detect_anomalies
        init_db()
        result = detect_anomalies.invoke({
            "table": "manufacturing_data",
            "columns": "temperature, vibration, pressure"
        })
        data = json.loads(result)
        assert "anomalies_detected" in data
        assert data["total_records"] == 2000

    def test_forecast_time_series(self):
        from tools.db_tools import init_db
        from tools.ml_tools import forecast_time_series
        init_db()
        result = forecast_time_series.invoke({
            "table": "manufacturing_data",
            "date_col": "timestamp",
            "value_col": "downtime_minutes",
            "periods": 7
        })
        data = json.loads(result)
        assert "predictions" in data or "error" in data


# ─── Visualization Tools Tests ───
class TestVizTools:

    def test_auto_visualize(self):
        from tools.viz_tools import auto_visualize
        data = json.dumps([
            {"station": "Assembly-A", "avg_defect": 0.12},
            {"station": "Welding", "avg_defect": 0.08},
            {"station": "Painting", "avg_defect": 0.15},
        ])
        result = auto_visualize.invoke({
            "data_json": data,
            "query_description": "Average defect rate by station"
        })
        fig_data = json.loads(result)
        assert "data" in fig_data  # Plotly figure has a 'data' key


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
