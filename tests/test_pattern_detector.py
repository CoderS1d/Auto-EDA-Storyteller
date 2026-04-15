"""Unit tests for PatternDetector."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eda.pattern_detector import PatternDetector


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------

@pytest.fixture()
def df_mixed() -> pd.DataFrame:
    """100-row DataFrame with numeric, skewed, categorical, and constant columns."""
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "constant": [1] * 100,
            "normal": rng.normal(0, 1, 100).tolist(),
            "skewed": rng.exponential(scale=2, size=100).tolist(),
            "category": (["a"] * 96 + ["b"] * 4),
        }
    )


@pytest.fixture()
def df_correlated() -> pd.DataFrame:
    return pd.DataFrame({
        "x": range(50),
        "y": [i * 1.01 for i in range(50)],   # near-perfect positive correlation
        "z": range(49, -1, -1),                # perfect negative correlation with x
    })


# ------------------------------------------------------------------
# detect() — top-level keys
# ------------------------------------------------------------------

def test_detect_returns_all_keys(df_mixed: pd.DataFrame) -> None:
    result = PatternDetector(df_mixed).detect()
    for key in ("outliers", "high_correlations", "skewed_columns",
                "class_imbalance", "time_patterns", "interesting_findings"):
        assert key in result, f"Missing key: {key}"


# ------------------------------------------------------------------
# outliers
# ------------------------------------------------------------------

def test_outliers_dict_per_numeric_column(df_mixed: pd.DataFrame) -> None:
    outliers = PatternDetector(df_mixed).detect()["outliers"]
    # constant column has zero IQR so it's skipped; normal and skewed should appear
    for col in ("normal", "skewed"):
        assert col in outliers

def test_outliers_entry_shape(df_mixed: pd.DataFrame) -> None:
    outliers = PatternDetector(df_mixed).detect()["outliers"]
    for col, info in outliers.items():
        assert "count" in info
        assert "pct" in info
        assert "examples" in info
        assert isinstance(info["count"], int)
        assert info["count"] >= 0
        assert len(info["examples"]) <= 3

def test_outliers_skip_zero_iqr_column(df_mixed: pd.DataFrame) -> None:
    # 'constant' column has zero IQR → should NOT appear in outliers
    outliers = PatternDetector(df_mixed).detect()["outliers"]
    assert "constant" not in outliers

def test_outliers_skip_high_pct_columns() -> None:
    # Uniform random has many IQR outliers by construction → pct > 40% → skipped
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"uniform": rng.uniform(0, 1000, 200)})
    outliers = PatternDetector(df).detect()["outliers"]
    # Either absent (skipped due to > 40%) or count is valid
    if "uniform" in outliers:
        assert outliers["uniform"]["pct"] <= 40.0


# ------------------------------------------------------------------
# high_correlations
# ------------------------------------------------------------------

def test_high_correlations_detected(df_correlated: pd.DataFrame) -> None:
    corr = PatternDetector(df_correlated).detect()["high_correlations"]
    assert len(corr) > 0

def test_high_correlations_entry_keys(df_correlated: pd.DataFrame) -> None:
    corr = PatternDetector(df_correlated).detect()["high_correlations"]
    for pair in corr:
        for k in ("col_a", "col_b", "correlation", "direction"):
            assert k in pair

def test_high_correlations_direction(df_correlated: pd.DataFrame) -> None:
    corr = PatternDetector(df_correlated).detect()["high_correlations"]
    # x ↔ y is positive; x ↔ z is negative
    pos = [p for p in corr if p["col_a"] == "x" and p["col_b"] == "y"]
    neg = [p for p in corr if p["col_a"] == "x" and p["col_b"] == "z"]
    if pos:
        assert pos[0]["direction"] == "positive"
    if neg:
        assert neg[0]["direction"] == "negative"

def test_high_correlations_sorted_by_abs(df_correlated: pd.DataFrame) -> None:
    corr = PatternDetector(df_correlated).detect()["high_correlations"]
    abs_vals = [abs(p["correlation"]) for p in corr]
    assert abs_vals == sorted(abs_vals, reverse=True)

def test_no_high_correlations_for_independent_columns() -> None:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    corr = PatternDetector(df).detect()["high_correlations"]
    assert corr == []


# ------------------------------------------------------------------
# skewed_columns
# ------------------------------------------------------------------

def test_skewed_columns_exponential_detected(df_mixed: pd.DataFrame) -> None:
    skewed = PatternDetector(df_mixed).detect()["skewed_columns"]
    cols = [d["column"] for d in skewed]
    assert "skewed" in cols

def test_skewed_columns_normal_excluded(df_mixed: pd.DataFrame) -> None:
    skewed = PatternDetector(df_mixed).detect()["skewed_columns"]
    cols = [d["column"] for d in skewed]
    assert "normal" not in cols

def test_skewed_columns_entry_keys(df_mixed: pd.DataFrame) -> None:
    skewed = PatternDetector(df_mixed).detect()["skewed_columns"]
    for entry in skewed:
        for k in ("column", "skewness", "direction", "severity"):
            assert k in entry

def test_skewed_columns_direction_right_for_exponential(df_mixed: pd.DataFrame) -> None:
    skewed = PatternDetector(df_mixed).detect()["skewed_columns"]
    entry = next(d for d in skewed if d["column"] == "skewed")
    assert entry["direction"] == "right"

def test_skewed_columns_severity_levels() -> None:
    rng = np.random.default_rng(1)
    # Very heavy right tail → severe skewness
    df = pd.DataFrame({"x": np.concatenate([rng.normal(0, 0.1, 190), [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]])})
    skewed = PatternDetector(df).detect()["skewed_columns"]
    entry = next((d for d in skewed if d["column"] == "x"), None)
    assert entry is not None
    assert entry["severity"] in {"moderate", "severe"}

def test_skewed_columns_sorted_by_abs_skewness(df_mixed: pd.DataFrame) -> None:
    skewed = PatternDetector(df_mixed).detect()["skewed_columns"]
    vals = [abs(d["skewness"]) for d in skewed]
    assert vals == sorted(vals, reverse=True)


# ------------------------------------------------------------------
# class_imbalance
# ------------------------------------------------------------------

def test_class_imbalance_detected(df_mixed: pd.DataFrame) -> None:
    imbalance = PatternDetector(df_mixed).detect()["class_imbalance"]
    cols = [r["column"] for r in imbalance]
    assert "category" in cols

def test_class_imbalance_entry_keys(df_mixed: pd.DataFrame) -> None:
    imbalance = PatternDetector(df_mixed).detect()["class_imbalance"]
    for rec in imbalance:
        for k in ("column", "majority_class", "majority_pct",
                  "minority_class", "minority_pct", "is_imbalanced"):
            assert k in rec

def test_class_imbalance_flagged_correctly(df_mixed: pd.DataFrame) -> None:
    imbalance = PatternDetector(df_mixed).detect()["class_imbalance"]
    rec = next(r for r in imbalance if r["column"] == "category")
    # 96 % 'a' → imbalanced
    assert rec["is_imbalanced"] is True
    assert rec["majority_class"] == "a"

def test_class_imbalance_balanced_not_flagged() -> None:
    df = pd.DataFrame({"bal": ["x"] * 50 + ["y"] * 50})
    imbalance = PatternDetector(df).detect()["class_imbalance"]
    rec = next((r for r in imbalance if r["column"] == "bal"), None)
    assert rec is not None
    assert rec["is_imbalanced"] is False


# ------------------------------------------------------------------
# time_patterns
# ------------------------------------------------------------------

def test_time_patterns_returned_for_datetime_col() -> None:
    dates = pd.date_range("2020-01-01", periods=100, freq="3D")
    df = pd.DataFrame({"ts": dates, "val": range(100)})
    time_pats = PatternDetector(df).detect()["time_patterns"]
    assert len(time_pats) == 1
    rec = time_pats[0]
    assert rec["column"] == "ts"
    assert rec["monthly_trend"] in {"increasing", "decreasing", "stable"}
    assert isinstance(rec["peak_month"], int)
    assert 1 <= rec["peak_month"] <= 12
    assert isinstance(rec["peak_day_of_week"], str)


def test_time_patterns_empty_without_datetime_column(df_mixed: pd.DataFrame) -> None:
    time_pats = PatternDetector(df_mixed).detect()["time_patterns"]
    assert time_pats == []


# ------------------------------------------------------------------
# interesting_findings
# ------------------------------------------------------------------

def test_interesting_findings_is_list(df_mixed: pd.DataFrame) -> None:
    findings = PatternDetector(df_mixed).detect()["interesting_findings"]
    assert isinstance(findings, list)

def test_interesting_findings_max_8(df_mixed: pd.DataFrame) -> None:
    findings = PatternDetector(df_mixed).detect()["interesting_findings"]
    assert len(findings) <= 8

def test_interesting_findings_are_strings(df_mixed: pd.DataFrame) -> None:
    findings = PatternDetector(df_mixed).detect()["interesting_findings"]
    assert all(isinstance(f, str) for f in findings)

def test_interesting_findings_includes_imbalance_text() -> None:
    df = pd.DataFrame({"label": ["yes"] * 90 + ["no"] * 10})
    findings = PatternDetector(df).detect()["interesting_findings"]
    assert any("label" in f.lower() for f in findings)


# ------------------------------------------------------------------
# severity_score
# ------------------------------------------------------------------

def test_severity_score_range(df_mixed: pd.DataFrame) -> None:
    score = PatternDetector(df_mixed).detect()  # noqa: F841
    s = PatternDetector(df_mixed).severity_score()
    assert 0.0 <= s <= 10.0

def test_severity_score_clean_data_high() -> None:
    rng = np.random.default_rng(7)
    # Well-behaved data, no nulls, no outliers, balanced
    df = pd.DataFrame({"a": rng.normal(0, 1, 300), "b": rng.normal(5, 1, 300)})
    score = PatternDetector(df).severity_score()
    assert score >= 7.0

def test_severity_score_bad_data_lower() -> None:
    # Heavy nulls + extreme skew + imbalance → lower score
    rng = np.random.default_rng(0)
    vals = rng.exponential(scale=0.01, size=200).tolist()
    vals[::4] = [None] * (200 // 4)  # 25% null
    df = pd.DataFrame({
        "sparse": vals,
        "label": ["majority"] * 180 + ["minority"] * 20,
    })
    # Build a fake profile so severity_score can read null %
    from eda.profiler import DataProfiler
    profile = DataProfiler(df).profile()
    score = PatternDetector(df, profile).severity_score()
    # Should be noticeably below 10
    assert score < 9.5


# ------------------------------------------------------------------
# Extended tests
# ------------------------------------------------------------------

def test_outlier_detection() -> None:
    """3 extreme salary values should appear in outliers["salary"]["count"]."""
    rng = np.random.default_rng(42)
    salary = rng.normal(50_000, 5_000, 97).tolist()
    salary += [500_000, 750_000, 1_000_000]  # 3 extreme outliers
    df = pd.DataFrame({"salary": salary})
    outliers = PatternDetector(df).detect()["outliers"]
    assert "salary" in outliers
    assert outliers["salary"]["count"] >= 3


def test_high_correlation_detected() -> None:
    """Two perfectly linearly-related columns must appear in high_correlations."""
    x = list(range(50))
    y = [v * 2.0 + 1.0 for v in x]  # r == 1.0
    df = pd.DataFrame({"x": x, "y": y})
    high_corr = PatternDetector(df).detect()["high_correlations"]
    match = [p for p in high_corr if {p["col_a"], p["col_b"]} == {"x", "y"}]
    assert len(match) > 0
    assert match[0]["correlation"] > 0.99


def test_interesting_findings_not_empty() -> None:
    """A df with imbalance and skew should produce at least one interesting finding."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "label": ["yes"] * 80 + ["no"] * 20,
        "score": rng.exponential(scale=2, size=100).tolist(),
    })
    findings = PatternDetector(df).detect()["interesting_findings"]
    assert isinstance(findings, list)
    assert len(findings) > 0
    assert all(isinstance(f, str) for f in findings)

