"""Prompt construction for EDA narratives and per-column insights."""
from __future__ import annotations

import json
import textwrap
from typing import Any


class PromptBuilder:
    """Build structured (system, user) prompt pairs for LLM-based EDA storytelling.

    Parameters
    ----------
    profile:
        Structured output of ``DataProfiler.profile()`` —
        ``{overview, columns, correlations, warnings}``.
    schema:
        Structured output of ``SchemaInferrer.infer()`` —
        ``{target_column_candidates, feature_columns, problem_type_hint,
           column_roles, dataset_description}``.
    patterns:
        Structured output of ``PatternDetector.detect()`` —
        ``{outliers, high_correlations, skewed_columns, class_imbalance,
           time_patterns, interesting_findings}``.
    """

    def __init__(
        self,
        profile: dict[str, Any],
        schema: dict[str, Any],
        patterns: dict[str, Any],
    ) -> None:
        self.profile = profile
        self.schema = schema
        self.patterns = patterns

    # ------------------------------------------------------------------
    # Public instance methods — all return (system_prompt, user_prompt)
    # ------------------------------------------------------------------

    def build_story_prompt(self) -> tuple[str, str]:
        """Return prompts asking the LLM for a full data story.

        Returns
        -------
        (system_prompt, user_prompt)
        """
        system = (
            "You are a senior data analyst and science communicator. "
            "You write clear, insightful data stories for business stakeholders "
            "who are not technical. Avoid jargon. Use concrete numbers. "
            "Write in plain English paragraphs."
        )

        overview = self.profile.get("overview", {})
        row_count = overview.get("row_count", "?")
        col_count = overview.get("col_count", "?")
        duplicates = overview.get("duplicate_rows", 0)
        null_pct = overview.get("null_percentage", 0)
        memory_mb = overview.get("memory_mb", "?")

        # Column roles summary (capped to avoid token bloat)
        column_roles = self.schema.get("column_roles", {})
        role_lines = [
            f"  {col}: {role}"
            for col, role in list(column_roles.items())[:20]
        ]
        roles_block = "\n".join(role_lines) if role_lines else "  (none)"

        # Interesting findings — top 5
        findings = self.patterns.get("interesting_findings", [])[:5]
        findings_block = (
            "\n".join(f"  - {f}" for f in findings) if findings else "  (none)"
        )

        # High correlations — top 5
        high_corr = self.patterns.get("high_correlations", [])[:5]
        corr_lines = [
            f"  {c['col_a']} ↔ {c['col_b']}: r={c['correlation']:.2f} ({c['direction']})"
            for c in high_corr
        ]
        corr_block = "\n".join(corr_lines) if corr_lines else "  None detected"

        # Data quality: nulls
        columns = self.profile.get("columns", {})
        high_null_cols = [
            f"  {col}: {meta.get('null_pct', 0):.1f}% missing"
            for col, meta in columns.items()
            if meta.get("null_pct", 0) > 10
        ]
        null_block = "\n".join(high_null_cols) if high_null_cols else "  None above 10%"

        # Data quality: outliers
        outliers = self.patterns.get("outliers", {})
        outlier_lines = [
            f"  {col}: {info['count']} rows ({info['pct']:.1f}%)"
            for col, info in outliers.items()
            if info.get("count", 0) > 0
        ]
        outlier_block = "\n".join(outlier_lines) if outlier_lines else "  None detected"

        problem_hint = self.schema.get("problem_type_hint", "unknown")
        target_candidates = self.schema.get("target_column_candidates", [])
        target_str = (
            f"{target_candidates[0]}" if target_candidates else "not identified"
        )

        user = textwrap.dedent(f"""\
            Here is a summary of a dataset I need you to analyse and explain.

            ## Dataset Overview
            Rows: {row_count} | Columns: {col_count} | Duplicates: {duplicates}
            Overall missing data: {null_pct:.1f}% | Memory: {memory_mb} MB
            Likely ML problem type: {problem_hint}
            Most likely target column: {target_str}

            ## Column Names and Roles
            {roles_block}

            ## Top Interesting Findings
            {findings_block}

            ## High Correlations (|r| > 0.7)
            {corr_block}

            ## Data Quality — Missing Data (> 10%)
            {null_block}

            ## Data Quality — Outlier Columns
            {outlier_block}

            ---
            Please respond with exactly three sections:

            **Data Story** (3 paragraphs)
            Write a narrative describing what this dataset contains, what patterns stand out, \
            and what the data quality is like. Speak to a business audience — no code, no statistical jargon.

            **Key Business Insights** (exactly 3 bullet points)
            Each bullet must state a concrete, actionable insight drawn from the numbers above.

            **Recommended Next Steps** (exactly 2 bullet points)
            Suggest the two most valuable next analytical steps for a data scientist working on this dataset.
        """)

        return system, user

    def build_column_explanation_prompt(self, column_name: str) -> tuple[str, str]:
        """Return prompts asking the LLM to explain a single column.

        Parameters
        ----------
        column_name:
            Name of the column to explain. Must exist in ``self.profile["columns"]``.

        Returns
        -------
        (system_prompt, user_prompt)
        """
        system = (
            "You are a data analyst explaining a single dataset column "
            "to a business user."
        )

        col_meta = self.profile.get("columns", {}).get(column_name, {})
        dtype = col_meta.get("dtype", "unknown")
        role = col_meta.get("inferred_role", "unknown")
        null_pct = col_meta.get("null_pct", 0)
        unique_count = col_meta.get("unique_count", "?")

        # Role-specific stats
        stat_lines: list[str] = [
            f"Column: {column_name}",
            f"Data type: {dtype}",
            f"Inferred role: {role}",
            f"Missing values: {null_pct:.1f}%",
            f"Unique values: {unique_count}",
        ]

        if role == "numeric":
            for key, label in [
                ("mean", "Mean"), ("median", "Median"), ("std", "Std dev"),
                ("min", "Min"), ("max", "Max"), ("skewness", "Skewness"),
            ]:
                val = col_meta.get(key)
                if val is not None:
                    stat_lines.append(f"{label}: {val}")
        elif role in ("categorical", "boolean"):
            top_vals = col_meta.get("top_5_values", [])
            if top_vals:
                top_str = ", ".join(
                    f"{v[0]} ({v[1]})" for v in top_vals[:5]
                )
                stat_lines.append(f"Top values (value, count): {top_str}")
            mode = col_meta.get("mode")
            if mode is not None:
                stat_lines.append(f"Mode: {mode}")
        elif role == "datetime":
            for key, label in [
                ("min_date", "Earliest"), ("max_date", "Latest"),
                ("range_days", "Range (days)"),
            ]:
                val = col_meta.get(key)
                if val is not None:
                    stat_lines.append(f"{label}: {val}")

        # Skewness warning from patterns
        skewed = self.patterns.get("skewed_columns", [])
        skew_entry = next(
            (s for s in skewed if s.get("column") == column_name), None
        )
        if skew_entry:
            stat_lines.append(
                f"Skewness: {skew_entry['skewness']:.2f} "
                f"({skew_entry['direction']}, {skew_entry['severity']})"
            )

        stats_block = "\n".join(stat_lines)

        user = textwrap.dedent(f"""\
            Here are the statistics for the column **{column_name}**:

            {stats_block}

            In exactly 2 sentences, explain:
            1. What this column most likely represents in a real-world business context.
            2. What is most notable about its distribution or data quality.

            Write for a non-technical business audience. Be specific — mention the actual numbers.
        """)

        return system, user

    def build_executive_summary_prompt(self) -> tuple[str, str]:
        """Return prompts asking the LLM for a one-paragraph executive summary.

        Returns
        -------
        (system_prompt, user_prompt)
        """
        system = (
            "You write crisp one-paragraph executive summaries of datasets for a CEO audience. "
            "Maximum 100 words. No bullet points. Focus on business relevance."
        )

        overview = self.profile.get("overview", {})
        row_count = overview.get("row_count", "?")
        col_count = overview.get("col_count", "?")
        dataset_description = self.schema.get("dataset_description", "")
        problem_hint = self.schema.get("problem_type_hint", "unknown")

        findings = self.patterns.get("interesting_findings", [])[:2]
        findings_str = (
            " ".join(findings) if findings else "No specific findings available."
        )

        user = textwrap.dedent(f"""\
            Dataset context: {dataset_description}
            Size: {row_count} rows, {col_count} columns.
            Likely use case: {problem_hint}.
            Notable findings: {findings_str}

            Write a single executive summary paragraph of no more than 100 words. \
            No bullet points. Focus on what matters to a business decision-maker.
        """)

        return system, user

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def format_profile_for_prompt(
        profile: dict[str, Any],
        max_cols: int = 15,
    ) -> str:
        """Serialize a structured profile dict into a token-efficient plaintext block.

        Parameters
        ----------
        profile:
            Output of ``DataProfiler.profile()``.
        max_cols:
            Maximum number of columns to include (sorted by null % descending
            so the most problematic columns appear first).

        Returns
        -------
        str
            Labeled lines — no JSON, no brackets — ready to paste into a prompt.
        """
        overview = profile.get("overview", {})
        lines: list[str] = [
            f"rows={overview.get('row_count', '?')}",
            f"cols={overview.get('col_count', '?')}",
            f"duplicate_rows={overview.get('duplicate_rows', 0)}",
            f"total_nulls={overview.get('total_nulls', 0)}",
            f"null_pct={overview.get('null_percentage', 0):.1f}%",
            f"memory_mb={overview.get('memory_mb', '?')}",
        ]

        columns: dict[str, Any] = profile.get("columns", {})
        # Sort columns by null_pct descending so most-problematic appear first
        sorted_cols = sorted(
            columns.items(),
            key=lambda item: item[1].get("null_pct", 0),
            reverse=True,
        )[:max_cols]

        lines.append("")
        lines.append("COLUMNS (name | role | dtype | null% | uniq_pct | notable_stat)")

        for col, meta in sorted_cols:
            role = meta.get("inferred_role", "?")
            dtype = meta.get("dtype", "?")
            null_pct = meta.get("null_pct", 0)
            uniq_pct = meta.get("unique_pct", 0)

            # Pick the single most informative extra stat for the column's role
            extra = ""
            if role == "numeric":
                skew = meta.get("skewness")
                mean = meta.get("mean")
                if skew is not None:
                    extra = f"skew={skew:.2f}"
                elif mean is not None:
                    extra = f"mean={mean:.2f}"
            elif role in ("categorical", "boolean"):
                top = meta.get("top_5_values", [])
                if top:
                    extra = f"top={top[0][0]}"
            elif role == "datetime":
                rng = meta.get("range_days")
                if rng is not None:
                    extra = f"range={rng}d"

            lines.append(
                f"  {col} | {role} | {dtype} | {null_pct:.1f}% | "
                f"{uniq_pct:.1f}% | {extra}"
            )

        # Correlations
        correlations: dict = profile.get("correlations", {})
        if correlations:
            lines.append("")
            lines.append("CORRELATIONS (|r|>0.3, Pearson)")
            for col_a, targets in list(correlations.items())[:5]:
                for col_b, r in list(targets.items())[:3]:
                    lines.append(f"  {col_a} ~ {col_b}: r={r:.3f}")

        # Warnings
        warnings = profile.get("warnings", [])
        if warnings:
            lines.append("")
            lines.append("WARNINGS")
            for w in warnings[:8]:
                lines.append(
                    f"  [{w.get('severity', '?').upper()}] "
                    f"{w.get('column', '?')}: {w.get('issue', '?')}"
                )

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Backward-compatible static methods (used by app.py compat path)
    # ------------------------------------------------------------------

    @staticmethod
    def build_eda_narrative_prompt(
        profile: dict[str, Any],
        patterns: dict[str, Any],
    ) -> str:
        """Return a single-string prompt for an executive EDA narrative.

        .. deprecated::
            Use the instance method :meth:`build_story_prompt` with the structured
            profile / schema / patterns dicts from the new EDA classes.
        """
        shape = profile.get("shape", ("?", "?"))
        high_missing = {
            col: pct
            for col, pct in profile.get("missing_pct", {}).items()
            if pct > 10
        }
        outliers = {
            col: cnt
            for col, cnt in patterns.get("outliers", {}).items()
            if cnt > 0
        }

        return (
            "You are a senior data scientist writing an executive summary of an EDA report.\n\n"
            f"Dataset overview:\n"
            f"- Rows: {shape[0]}, Columns: {shape[1]}\n"
            f"- Numeric columns: {profile.get('numeric_columns', [])}\n"
            f"- Categorical columns: {profile.get('categorical_columns', [])}\n"
            f"- Duplicate rows: {profile.get('duplicates', 0)}\n"
            f"- Memory usage: {profile.get('memory_usage_mb', '?')} MB\n\n"
            f"Missing data (columns with > 10% missing):\n"
            f"{json.dumps(high_missing, indent=2) if high_missing else 'None'}\n\n"
            f"Columns with IQR outliers:\n"
            f"{json.dumps(outliers, indent=2) if outliers else 'None'}\n\n"
            f"Highly skewed columns (|skewness| > 1): {list(patterns.get('skewness', {}).keys())}\n"
            f"High-cardinality columns: {patterns.get('high_cardinality', [])}\n"
            f"Constant columns: {patterns.get('constant_columns', [])}\n"
            f"Nearly-constant columns: {patterns.get('nearly_constant_columns', [])}\n"
            f"Highly correlated pairs (|r| ≥ 0.9): {patterns.get('high_correlation_pairs', [])}\n\n"
            "Write a concise, insightful 3–5 paragraph narrative covering:\n"
            "1. Dataset size and structure\n"
            "2. Data quality issues (missing data, duplicates, constants)\n"
            "3. Notable statistical patterns (outliers, skewness, correlations)\n"
            "4. Recommended next steps for the analyst\n\n"
            "Use plain, professional language suitable for a business audience.\n"
        )

    @staticmethod
    def build_column_insight_prompt(col_name: str, stats: dict[str, Any]) -> str:
        """Return a single-string prompt for a short per-column insight.

        .. deprecated::
            Use the instance method :meth:`build_column_explanation_prompt`.
        """
        return (
            f"You are a data analyst. Given the following statistics for column '{col_name}':\n\n"
            f"{json.dumps(stats, indent=2, default=str)}\n\n"
            "Write 2–3 sentences describing:\n"
            "- What this column likely represents\n"
            "- Any noteworthy statistical characteristics\n"
            "- A recommendation for how to handle this column before modelling\n"
        )
