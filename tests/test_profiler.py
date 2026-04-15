"""Unit tests for DataProfiler."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eda.profiler import DataProfiler

_SEVERITY_RANK = {"low": 0, "medium": 1, "high": 2}


@pytest.fixture()
def simple_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "age": [25, 30, None, 40, 50],
            "salary": [50_000.0, 60_000.0, 70_000.0, 80_000.0, 90_000.0],
            "city": ["NYC", "LA", "NYC", "LA", "NYC"],
        }
    )


@pytest.fixture()
def sample_df() -> pd.DataFrame:
    """100-row realistic HR dataset used by the extended test suite."""
    rng = np.random.default_rng(42)
    n = 100
    # age: integer, 5 % nulls
    ages = rng.integers(22, 65, size=n).astype(float)
    null_idx = rng.choice(n, size=5, replace=False)
    ages[null_idx] = np.nan
    # salary: right-skewed (exponential)
    salary = rng.exponential(scale=50_000, size=n)
    # department: 5 balanced categories
    departments = rng.choice(
        ["Engineering", "Sales", "HR", "Finance", "Legal"], size=n
    )
    # join_date: datetime column
    join_dates = pd.date_range("2015-01-01", periods=n, freq="30D")
    # employee_id: sequential unique ints (should be flagged id_like)
    employee_ids = np.arange(1001, 1001 + n)
    return pd.DataFrame(
        {
            "age": ages,
            "salary": salary,
            "department": departments,
            "join_date": join_dates,
            "employee_id": employee_ids,
        }
    )


# ------------------------------------------------------------------
# Overview
# ------------------------------------------------------------------

def test_overview_shape(simple_df: pd.DataFrame) -> None:
    result = DataProfiler(simple_df).profile()
    assert result["overview"]["row_count"] == 5
    assert result["overview"]["col_count"] == 3


def test_overview_duplicate_rows() -> None:
    df = pd.DataFrame({"a": [1, 1, 2]})
    result = DataProfiler(df).profile()
    assert result["overview"]["duplicate_rows"] == 1


def test_overview_no_duplicates(simple_df: pd.DataFrame) -> None:
    result = DataProfiler(simple_df).profile()
    assert result["overview"]["duplicate_rows"] == 0


def test_overview_total_nulls(simple_df: pd.DataFrame) -> None:
    result = DataProfiler(simple_df).profile()
    assert result["overview"]["total_nulls"] == 1


def test_overview_null_percentage(simple_df: pd.DataFrame) -> None:
    # 1 null out of 15 cells = 6.67 %
    result = DataProfiler(simple_df).profile()
    assert result["overview"]["null_percentage"] == pytest.approx(6.67, abs=0.1)


def test_overview_memory_positive(simple_df: pd.DataFrame) -> None:
    result = DataProfiler(simple_df).profile()
    assert result["overview"]["memory_mb"] > 0


def test_overview_dtypes_summary(simple_df: pd.DataFrame) -> None:
    result = DataProfiler(simple_df).profile()
    dtypes = result["overview"]["dtypes_summary"]
    assert sum(dtypes.values()) == 3  # one entry per column


# ------------------------------------------------------------------
# Column profiles — basic fields
# ------------------------------------------------------------------

def test_columns_keys_present(simple_df: pd.DataFrame) -> None:
    result = DataProfiler(simple_df).profile()
    assert set(result["columns"]) == {"age", "salary", "city"}


def test_column_null_count(simple_df: pd.DataFrame) -> None:
    result = DataProfiler(simple_df).profile()
    assert result["columns"]["age"]["null_count"] == 1
    assert result["columns"]["salary"]["null_count"] == 0


def test_column_null_pct(simple_df: pd.DataFrame) -> None:
    result = DataProfiler(simple_df).profile()
    assert result["columns"]["age"]["null_pct"] == 20.0


def test_column_unique_count(simple_df: pd.DataFrame) -> None:
    result = DataProfiler(simple_df).profile()
    assert result["columns"]["city"]["unique_count"] == 2


# ------------------------------------------------------------------
# Inferred roles
# ------------------------------------------------------------------

def test_inferred_role_numeric(simple_df: pd.DataFrame) -> None:
    result = DataProfiler(simple_df).profile()
    assert result["columns"]["salary"]["inferred_role"] == "numeric"


def test_inferred_role_categorical(simple_df: pd.DataFrame) -> None:
    result = DataProfiler(simple_df).profile()
    assert result["columns"]["city"]["inferred_role"] == "categorical"


def test_inferred_role_boolean() -> None:
    df = pd.DataFrame({"flag": [True, False, True]})
    result = DataProfiler(df).profile()
    assert result["columns"]["flag"]["inferred_role"] == "boolean"


def test_inferred_role_id_like() -> None:
    df = pd.DataFrame({"id": range(100)})
    result = DataProfiler(df).profile()
    assert result["columns"]["id"]["inferred_role"] == "id_like"


def test_inferred_role_text() -> None:
    df = pd.DataFrame({"review": [
        "this is a very good product",
        "not worth the money at all",
        "absolutely fantastic highly recommend",
    ]})
    result = DataProfiler(df).profile()
    assert result["columns"]["review"]["inferred_role"] == "text"


# ------------------------------------------------------------------
# Numeric stats
# ------------------------------------------------------------------

def test_numeric_stats_present(simple_df: pd.DataFrame) -> None:
    col = DataProfiler(simple_df).profile()["columns"]["salary"]
    for key in ("mean", "median", "std", "min", "max", "q25", "q75", "skewness", "kurtosis", "zeros_pct"):
        assert key in col, f"Missing key: {key}"


def test_numeric_mean(simple_df: pd.DataFrame) -> None:
    col = DataProfiler(simple_df).profile()["columns"]["salary"]
    assert col["mean"] == pytest.approx(70_000.0, rel=1e-3)


def test_numeric_zeros_pct() -> None:
    df = pd.DataFrame({"x": [0, 0, 1, 2, 3]})
    col = DataProfiler(df).profile()["columns"]["x"]
    assert col["zeros_pct"] == pytest.approx(40.0)


# ------------------------------------------------------------------
# Categorical stats
# ------------------------------------------------------------------

def test_categorical_top5_present(simple_df: pd.DataFrame) -> None:
    col = DataProfiler(simple_df).profile()["columns"]["city"]
    assert "top_5_values" in col
    assert isinstance(col["top_5_values"], list)


def test_categorical_mode(simple_df: pd.DataFrame) -> None:
    col = DataProfiler(simple_df).profile()["columns"]["city"]
    assert col["mode"] == "NYC"


# ------------------------------------------------------------------
# Datetime stats
# ------------------------------------------------------------------

def test_datetime_stats() -> None:
    df = pd.DataFrame({"ts": pd.to_datetime(["2023-01-01", "2023-06-01", "2024-01-01"])})
    col = DataProfiler(df).profile()["columns"]["ts"]
    assert col["inferred_role"] == "datetime"
    assert "min_date" in col
    assert "max_date" in col
    assert col["range_days"] == 365


# ------------------------------------------------------------------
# Correlations
# ------------------------------------------------------------------

def test_correlations_only_strong_pairs() -> None:
    import numpy as np
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "x": range(50),
        "y": [i * 1.01 for i in range(50)],  # near-perfect correlation
        "z": rng.normal(size=50),             # independent
    })
    corr = DataProfiler(df).profile()["correlations"]
    # x ↔ y should appear
    assert "x" in corr and "y" in corr["x"]
    # z should not correlate strongly with x or y
    assert "z" not in corr.get("x", {})


def test_correlations_empty_for_single_numeric() -> None:
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    corr = DataProfiler(df).profile()["correlations"]
    assert corr == {}


# ------------------------------------------------------------------
# Warnings
# ------------------------------------------------------------------

def test_warnings_high_nulls() -> None:
    df = pd.DataFrame({"sparse": [None] * 8 + [1, 2]})  # 80 % null
    warnings = DataProfiler(df).profile()["warnings"]
    cols = [w["column"] for w in warnings]
    assert "sparse" in cols


def test_warnings_constant_column() -> None:
    df = pd.DataFrame({"c": [1] * 10})
    warnings = DataProfiler(df).profile()["warnings"]
    w = next(w for w in warnings if w["column"] == "c")
    assert w["severity"] == "high"


def test_warnings_high_skewness() -> None:
    import numpy as np
    df = pd.DataFrame({"exp": np.random.default_rng(0).exponential(scale=0.1, size=200)})
    warnings = DataProfiler(df).profile()["warnings"]
    skew_warnings = [w for w in warnings if "skewness" in w["issue"].lower()]
    assert len(skew_warnings) > 0


def test_warnings_id_like_flagged() -> None:
    df = pd.DataFrame({"id": range(100), "val": range(100)})
    warnings = DataProfiler(df).profile()["warnings"]
    id_warns = [w for w in warnings if "identifier" in w["issue"].lower()]
    assert len(id_warns) > 0


# ------------------------------------------------------------------
# to_markdown_table
# ------------------------------------------------------------------

def test_to_markdown_table_contains_column_name(simple_df: pd.DataFrame) -> None:
    md = DataProfiler(simple_df).to_markdown_table("salary")
    assert "salary" in md


def test_to_markdown_table_contains_pipe_separators(simple_df: pd.DataFrame) -> None:
    md = DataProfiler(simple_df).to_markdown_table("city")
    assert "|" in md


def test_to_markdown_table_raises_for_unknown_column(simple_df: pd.DataFrame) -> None:
    with pytest.raises(KeyError):
        DataProfiler(simple_df).to_markdown_table("nonexistent")


# ------------------------------------------------------------------
# sample_df — integration-style tests
# ------------------------------------------------------------------

def test_profile_overview_keys(sample_df: pd.DataFrame) -> None:
    result = DataProfiler(sample_df).profile()
    assert {"overview", "columns", "correlations", "warnings"} <= set(result.keys())


def test_numeric_column_stats(sample_df: pd.DataFrame) -> None:
    col = DataProfiler(sample_df).profile()["columns"]["age"]
    for key in ("mean", "median", "std", "skewness"):
        assert key in col, f"Missing numeric stat: {key}"
        assert isinstance(col[key], (int, float))


def test_id_detection(sample_df: pd.DataFrame) -> None:
    result = DataProfiler(sample_df).profile()
    assert result["columns"]["employee_id"]["inferred_role"] == "id_like"


@pytest.mark.parametrize("null_pct", [5, 30, 60])
def test_null_warning_generated(null_pct: int) -> None:
    """Null warnings are only emitted when null_pct exceeds the 30 % threshold."""
    n = 100
    n_null = int(n * null_pct / 100)
    rng = np.random.default_rng(0)
    vals: list = [None] * n_null + rng.normal(10, 2, n - n_null).tolist()
    # anchor: 5 balanced categories — avoids triggering unrelated warnings
    anchor = (["A", "B", "C", "D", "E"] * (n // 5 + 1))[:n]
    df = pd.DataFrame({"sparse_col": vals, "anchor": anchor})
    warnings = DataProfiler(df).profile()["warnings"]
    null_warns = [
        w for w in warnings
        if w["column"] == "sparse_col" and "null" in w["issue"].lower()
    ]
    if null_pct > 30:  # profiler threshold is strictly > 30.0
        assert len(null_warns) > 0, f"Expected null warning at {null_pct}% nulls"
        assert _SEVERITY_RANK[null_warns[0]["severity"]] >= _SEVERITY_RANK["medium"]
    else:
        assert len(null_warns) == 0, f"Unexpected null warning at {null_pct}% nulls"

