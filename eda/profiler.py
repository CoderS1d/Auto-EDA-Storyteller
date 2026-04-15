"""Data profiling module — descriptive statistics for a DataFrame."""
from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Thresholds used across the class
_ID_RATIO = 0.95        # nunique / n  → id_like
_CAT_NUNIQUE = 10       # nunique ≤ this → categorical
_TEXT_WORD_MEAN = 3     # mean word count > this → text
_HIGH_NULL = 30.0       # null % threshold for warning
_HIGH_SKEW = 2.0        # |skewness| threshold for warning
_LOW_CARD_NUM = 10      # numeric nunique ≤ this → may be categorical
_CORR_MIN = 0.3         # |r| threshold for correlation inclusion


class DataProfiler:
    """Compute a comprehensive, structured statistical profile of a DataFrame."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.copy()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def profile(self) -> dict[str, Any]:
        """Return a structured profile dict with keys:
        ``overview``, ``columns``, ``correlations``, ``warnings``.
        """
        logger.info("Profiling DataFrame: %d rows × %d cols", *self.df.shape)
        return {
            "overview": self._overview(),
            "columns": {col: self._profile_column(col) for col in self.df.columns},
            "correlations": self._correlations(),
            "warnings": self._warnings(),
        }

    def to_markdown_table(self, column_name: str) -> str:
        """Format a single column's profile stats as a Markdown table.

        Raises:
            KeyError: If *column_name* is not in the DataFrame.
        """
        if column_name not in self.df.columns:
            raise KeyError(f"Column '{column_name}' not found in DataFrame.")

        stats = self._profile_column(column_name)
        rows: list[tuple[str, str]] = []

        # Always-present fields
        always = ["dtype", "inferred_role", "null_count", "null_pct",
                  "unique_count", "unique_pct"]
        for key in always:
            rows.append((key, str(stats.get(key, "—"))))

        # Role-specific extras
        for key, val in stats.items():
            if key in always:
                continue
            if isinstance(val, list):
                val = ", ".join(f"{v[0]}={v[1]}" for v in val) if val and isinstance(val[0], (list, tuple)) else str(val)
            rows.append((key, str(val)))

        col_w = max(len(r[0]) for r in rows)
        val_w = max(len(r[1]) for r in rows)
        sep = f"|{'-' * (col_w + 2)}|{'-' * (val_w + 2)}|"
        header = f"| {'Stat':<{col_w}} | {'Value':<{val_w}} |"
        lines = [f"### `{column_name}`", header, sep]
        for key, val in rows:
            lines.append(f"| {key:<{col_w}} | {val:<{val_w}} |")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Overview
    # ------------------------------------------------------------------

    def _overview(self) -> dict[str, Any]:
        df = self.df
        n_rows, n_cols = df.shape
        total_nulls = int(df.isnull().sum().sum())
        total_cells = n_rows * n_cols if n_rows * n_cols > 0 else 1

        dtype_counts: Counter[str] = Counter(str(dt) for dt in df.dtypes)

        return {
            "row_count": n_rows,
            "col_count": n_cols,
            "duplicate_rows": int(df.duplicated().sum()),
            "total_nulls": total_nulls,
            "null_percentage": round(total_nulls / total_cells * 100, 2),
            "memory_mb": round(df.memory_usage(deep=True).sum() / 1_000_000, 3),
            "dtypes_summary": dict(dtype_counts),
        }

    # ------------------------------------------------------------------
    # Per-column profiling
    # ------------------------------------------------------------------

    def _profile_column(self, col: str) -> dict[str, Any]:
        series = self.df[col]
        n = max(len(series), 1)
        null_count = int(series.isnull().sum())
        unique_count = int(series.nunique(dropna=True))

        base: dict[str, Any] = {
            "dtype": str(series.dtype),
            "inferred_role": self._infer_role(series),
            "null_count": null_count,
            "null_pct": round(null_count / n * 100, 1),
            "unique_count": unique_count,
            "unique_pct": round(unique_count / n * 100, 1),
        }

        role = base["inferred_role"]

        if role in {"numeric", "id_like"} and pd.api.types.is_numeric_dtype(series):
            base.update(self._numeric_stats(series))
        elif role == "datetime" or pd.api.types.is_datetime64_any_dtype(series):
            base.update(self._datetime_stats(series))
        elif role in {"categorical", "boolean", "text"}:
            base.update(self._categorical_stats(series))
        # For id_like non-numeric, fall back to categorical stats
        elif role == "id_like":
            base.update(self._categorical_stats(series))

        return base

    # ------------------------------------------------------------------
    # Role inference
    # ------------------------------------------------------------------

    def _infer_role(self, series: pd.Series) -> str:  # noqa: C901
        n = max(len(series), 1)
        nunique = series.nunique(dropna=True)

        if pd.api.types.is_bool_dtype(series):
            return "boolean"

        if pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"

        if pd.api.types.is_numeric_dtype(series):
            if nunique / n >= _ID_RATIO and nunique > _CAT_NUNIQUE:
                return "id_like"
            if nunique <= _LOW_CARD_NUM:
                return "categorical"
            return "numeric"

        # Object / string columns
        if nunique / n >= _ID_RATIO and nunique > _CAT_NUNIQUE:
            return "id_like"

        non_null = series.dropna().astype(str)
        if len(non_null) > 0:
            mean_words = non_null.str.split().apply(len).mean()
            if mean_words > _TEXT_WORD_MEAN:
                return "text"

        if nunique <= _CAT_NUNIQUE:
            return "categorical"

        return "categorical"

    # ------------------------------------------------------------------
    # Type-specific stats
    # ------------------------------------------------------------------

    def _numeric_stats(self, series: pd.Series) -> dict[str, Any]:
        clean = series.dropna()
        if len(clean) == 0:
            return {}
        q25, q75 = float(clean.quantile(0.25)), float(clean.quantile(0.75))
        zeros_pct = round((clean == 0).sum() / max(len(clean), 1) * 100, 1)
        return {
            "mean": round(float(clean.mean()), 4),
            "median": round(float(clean.median()), 4),
            "std": round(float(clean.std()), 4),
            "min": round(float(clean.min()), 4),
            "max": round(float(clean.max()), 4),
            "q25": round(q25, 4),
            "q75": round(q75, 4),
            "skewness": round(float(clean.skew()), 2),
            "kurtosis": round(float(clean.kurt()), 2),
            "zeros_pct": zeros_pct,
        }

    def _categorical_stats(self, series: pd.Series) -> dict[str, Any]:
        counts = series.value_counts(dropna=False)
        top5 = [[str(v), int(c)] for v, c in counts.head(5).items()]
        mode_val = counts.index[0] if len(counts) > 0 else None
        return {
            "top_5_values": top5,
            "mode": str(mode_val) if mode_val is not None else None,
        }

    def _datetime_stats(self, series: pd.Series) -> dict[str, Any]:
        clean = pd.to_datetime(series, errors="coerce").dropna()
        if len(clean) == 0:
            return {}
        min_dt = clean.min()
        max_dt = clean.max()
        range_days = (max_dt - min_dt).days
        return {
            "min_date": str(min_dt.date()),
            "max_date": str(max_dt.date()),
            "range_days": range_days,
        }

    # ------------------------------------------------------------------
    # Correlations
    # ------------------------------------------------------------------

    def _correlations(self) -> dict[str, dict[str, float]]:
        numeric_df = self.df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            return {}
        corr_matrix = numeric_df.corr(method="pearson")
        cols = corr_matrix.columns.tolist()
        result: dict[str, dict[str, float]] = {}
        for i, c1 in enumerate(cols):
            for j, c2 in enumerate(cols):
                if i >= j:
                    continue
                val = round(float(corr_matrix.loc[c1, c2]), 3)
                if abs(val) > _CORR_MIN:
                    result.setdefault(c1, {})[c2] = val
                    result.setdefault(c2, {})[c1] = val
        return result

    # ------------------------------------------------------------------
    # Warnings
    # ------------------------------------------------------------------

    def _warnings(self) -> list[dict[str, str]]:
        issues: list[dict[str, str]] = []
        n = max(len(self.df), 1)

        for col in self.df.columns:
            series = self.df[col]
            nunique = series.nunique(dropna=True)

            # High nulls
            null_pct = series.isnull().mean() * 100
            if null_pct > _HIGH_NULL:
                severity = "high" if null_pct > 60 else "medium"
                issues.append({
                    "column": col,
                    "issue": f"{null_pct:.1f}% null values",
                    "severity": severity,
                })

            # Constant column
            if nunique <= 1:
                issues.append({
                    "column": col,
                    "issue": "Constant column — single distinct value",
                    "severity": "high",
                })
                continue  # no further checks make sense

            # Suspected ID used as feature
            if self._infer_role(series) == "id_like":
                issues.append({
                    "column": col,
                    "issue": (
                        f"High cardinality ({nunique}/{n} unique) — "
                        "suspected identifier; not useful as a feature"
                    ),
                    "severity": "medium",
                })

            # High skewness for numeric columns
            if pd.api.types.is_numeric_dtype(series):
                clean = series.dropna()
                if len(clean) > 1:
                    skew = abs(float(clean.skew()))
                    if skew > _HIGH_SKEW:
                        issues.append({
                            "column": col,
                            "issue": f"High skewness ({skew:.2f}) — consider log/Box-Cox transform",
                            "severity": "medium",
                        })

                # Low cardinality numeric — may be categorical
                if 1 < nunique <= _LOW_CARD_NUM:
                    issues.append({
                        "column": col,
                        "issue": (
                            f"Low cardinality numeric ({nunique} unique values) — "
                            "may be an encoded categorical"
                        ),
                        "severity": "low",
                    })

        return issues
