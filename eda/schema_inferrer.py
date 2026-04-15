"""Schema inference — dataset-level role assignment and problem-type hinting."""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# Column-name keywords that strongly suggest a prediction target
_TARGET_KEYWORDS = {"target", "label", "y", "outcome", "churn", "price", "sales"}

# Null % above which a column is classified as "high_null"
_HIGH_NULL_PCT = 50.0


class SchemaInferrer:
    """Infer dataset-level schema: column roles, target candidates, and problem type.

    Parameters
    ----------
    df:
        The raw DataFrame to analyse.
    profile:
        Output of :meth:`DataProfiler.profile`. When supplied, per-column
        statistics are read directly from it; otherwise they are recomputed
        on the fly. Pass ``None`` (default) when using the class standalone.
    """

    def __init__(self, df: pd.DataFrame, profile: dict | None = None) -> None:
        self.df = df
        self._profile: dict[str, Any] = profile or {}
        self._col_profiles: dict[str, Any] = self._profile.get("columns", {})

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def infer(self) -> dict[str, Any]:
        """Return a structured schema inference dict with five top-level keys.

        Keys
        ----
        target_column_candidates  list[str]       Ranked likely target columns.
        feature_columns           list[str]       Non-ID, non-datetime columns.
        problem_type_hint         str             Heuristic ML task type.
        column_roles              dict[str, str]  Role per column.
        dataset_description       str             2-sentence plain-English summary.
        """
        column_roles = self._compute_column_roles()
        target_candidates = self._rank_target_candidates(column_roles)
        feature_cols = self._feature_columns(column_roles)
        problem_hint = self._problem_type_hint(target_candidates, column_roles)
        description = self._dataset_description(column_roles, target_candidates, problem_hint)

        logger.info(
            "Schema inferred: %d cols, problem_type=%s, %d target candidate(s)",
            len(column_roles), problem_hint, len(target_candidates),
        )
        return {
            "target_column_candidates": target_candidates,
            "feature_columns": feature_cols,
            "problem_type_hint": problem_hint,
            "column_roles": column_roles,
            "dataset_description": description,
        }

    def summary_for_llm(self) -> str:
        """Concise plain-text schema summary (~≤600 tokens) for LLM prompt injection."""
        data = self.infer()
        ov = self._profile.get("overview", {})

        lines: list[str] = [
            "=== DATASET SCHEMA SUMMARY ===",
            (
                f"Rows: {ov.get('row_count', len(self.df))} | "
                f"Columns: {ov.get('col_count', len(self.df.columns))} | "
                f"Memory: {ov.get('memory_mb', '?')} MB"
            ),
            f"Inferred problem type: {data['problem_type_hint']}",
            "",
            "Description:",
            data["dataset_description"],
            "",
            "Target column candidates (ranked):",
        ]

        if data["target_column_candidates"]:
            for col in data["target_column_candidates"][:5]:
                cp = self._col_profiles.get(col, {})
                lines.append(
                    f"  - {col}  "
                    f"(role={cp.get('inferred_role', '?')}, "
                    f"null={cp.get('null_pct', '?')}%)"
                )
        else:
            lines.append("  (none identified)")

        feature_list = data["feature_columns"]
        truncated = feature_list[:20]
        suffix = " …" if len(feature_list) > 20 else ""
        lines += [
            "",
            "Feature columns:",
            f"  {', '.join(truncated)}{suffix}",
            "",
            "Column roles:",
        ]
        for col, role in data["column_roles"].items():
            lines.append(f"  {col}: {role}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Column roles
    # ------------------------------------------------------------------

    def _compute_column_roles(self) -> dict[str, str]:  # noqa: C901
        roles: dict[str, str] = {}
        n = max(len(self.df), 1)

        for col in self.df.columns:
            series = self.df[col]
            cp = self._col_profiles.get(col, {})
            inferred = cp.get("inferred_role", "")
            null_pct = cp.get("null_pct", float(series.isnull().mean() * 100))
            nunique = series.nunique(dropna=True)

            # Constant column — overrides everything else
            if nunique <= 1:
                roles[col] = "constant"
                continue

            # High null — flag prominently regardless of type
            if null_pct > _HIGH_NULL_PCT:
                roles[col] = "high_null"
                continue

            if inferred == "id_like" or (
                not inferred
                and pd.api.types.is_numeric_dtype(series)
                and nunique / n >= 0.95
                and nunique > 10
            ):
                roles[col] = "id"
            elif inferred == "datetime" or pd.api.types.is_datetime64_any_dtype(series):
                roles[col] = "datetime"
            elif inferred == "text":
                roles[col] = "text"
            elif inferred == "numeric" or (
                pd.api.types.is_numeric_dtype(series) and nunique > 10
            ):
                roles[col] = "numeric_feature"
            else:
                # categorical, boolean, low-cardinality numeric, object
                roles[col] = "categorical_feature"

        return roles

    # ------------------------------------------------------------------
    # Target candidate ranking
    # ------------------------------------------------------------------

    def _rank_target_candidates(self, column_roles: dict[str, str]) -> list[str]:
        """Return columns likely to be prediction targets, best-first."""
        _excluded = {"id", "datetime", "text", "constant", "high_null"}
        candidates: list[tuple[float, str]] = []

        for col, role in column_roles.items():
            if role in _excluded:
                continue

            series = self.df[col]
            cp = self._col_profiles.get(col, {})
            nunique = series.nunique(dropna=True)
            n = max(len(series), 1)
            null_pct = cp.get("null_pct", float(series.isnull().mean() * 100))

            # Skip columns that are essentially unique (unlikely targets)
            if nunique / n > 0.9 and nunique > 20:
                continue

            score = 0.0

            # Criterion 1: name contains target keywords (+10 on match)
            tokens = col.lower().replace("-", " ").replace("_", " ").split()
            if any(kw in tokens or col.lower() == kw for kw in _TARGET_KEYWORDS):
                score += 10.0

            # Criterion 2: low null percentage (max +10 when 0 % null)
            score += max(0.0, 10.0 - null_pct / 10.0)

            # Criterion 3: good variance / cardinality
            if pd.api.types.is_numeric_dtype(series):
                std = cp.get("std")
                if std is None:
                    clean = series.dropna()
                    std = float(clean.std()) if len(clean) > 1 else 0.0
                if std > 0:
                    score += 2.0
            else:
                if 2 <= nunique <= 10:
                    score += 2.0

            candidates.append((score, col))

        candidates.sort(key=lambda x: (-x[0], x[1]))
        return [col for _, col in candidates]

    # ------------------------------------------------------------------
    # Feature columns
    # ------------------------------------------------------------------

    def _feature_columns(self, column_roles: dict[str, str]) -> list[str]:
        """All columns except IDs, datetimes, constants, and high-null columns."""
        excluded = {"id", "datetime", "constant", "high_null"}
        return [col for col, role in column_roles.items() if role not in excluded]

    # ------------------------------------------------------------------
    # Problem-type hinting
    # ------------------------------------------------------------------

    def _problem_type_hint(
        self, target_candidates: list[str], column_roles: dict[str, str]
    ) -> str:
        # Presence of any datetime column → time-series
        if any(r == "datetime" for r in column_roles.values()):
            return "time_series"

        if not target_candidates:
            return "clustering"

        top = target_candidates[0]
        series = self.df[top]
        cp = self._col_profiles.get(top, {})
        nunique = series.nunique(dropna=True)
        inferred = cp.get("inferred_role", "")

        if pd.api.types.is_numeric_dtype(series) and inferred not in {"categorical"}:
            if nunique == 2:
                return "binary_classification"
            if nunique <= 10:
                return "multiclass_classification"
            return "regression"

        # Categorical target
        if nunique == 2:
            return "binary_classification"
        if 3 <= nunique <= 10:
            return "multiclass_classification"

        return "unknown"

    # ------------------------------------------------------------------
    # Dataset description
    # ------------------------------------------------------------------

    def _dataset_description(
        self,
        column_roles: dict[str, str],
        target_candidates: list[str],
        problem_hint: str,
    ) -> str:
        n_rows = len(self.df)
        n_cols = len(self.df.columns)
        numeric_cols = [c for c, r in column_roles.items() if r == "numeric_feature"]
        cat_cols = [c for c, r in column_roles.items() if r == "categorical_feature"]
        dt_cols = [c for c, r in column_roles.items() if r == "datetime"]

        parts: list[str] = []
        if numeric_cols:
            sample = ", ".join(numeric_cols[:3]) + ("…" if len(numeric_cols) > 3 else "")
            parts.append(f"{len(numeric_cols)} numeric feature(s) ({sample})")
        if cat_cols:
            sample = ", ".join(cat_cols[:3]) + ("…" if len(cat_cols) > 3 else "")
            parts.append(f"{len(cat_cols)} categorical feature(s) ({sample})")
        if dt_cols:
            parts.append(f"{len(dt_cols)} date/time column(s) ({', '.join(dt_cols)})")
        feature_summary = ", ".join(parts) if parts else "mixed features"

        sentence1 = (
            f"The dataset has {n_rows:,} rows and {n_cols} columns, "
            f"comprising {feature_summary}."
        )

        if problem_hint == "regression" and target_candidates:
            sentence2 = (
                f"It appears suitable for a regression task predicting '{target_candidates[0]}'."
            )
        elif problem_hint == "binary_classification" and target_candidates:
            sentence2 = (
                f"It appears suitable for binary classification on '{target_candidates[0]}'."
            )
        elif problem_hint == "multiclass_classification" and target_candidates:
            sentence2 = (
                f"It appears suitable for multiclass classification on '{target_candidates[0]}'."
            )
        elif problem_hint == "time_series":
            sentence2 = (
                "The presence of datetime columns suggests a time-series analysis task."
            )
        elif problem_hint == "clustering":
            sentence2 = (
                "No clear target column was identified; "
                "unsupervised clustering may be appropriate."
            )
        else:
            sentence2 = (
                "The prediction task type could not be determined "
                "from the column structure alone."
            )

        return f"{sentence1} {sentence2}"
