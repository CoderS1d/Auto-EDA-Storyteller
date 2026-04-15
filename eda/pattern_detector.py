"""Pattern detection — outliers, correlations, skewness, imbalance, time patterns."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Tuneable thresholds
_HIGH_CORR_THRESHOLD = 0.7       # |r| above which a pair is flagged
_MAX_OUTLIER_PCT = 40.0          # skip column if IQR flags > 40 % of rows
_SKEW_MILD = 0.5
_SKEW_MODERATE = 1.0
_SKEW_SEVERE = 2.0
_IMBALANCE_THRESHOLD = 80.0      # majority_pct % above which flag is_imbalanced
_CAT_MAX_UNIQUE = 20             # categorical columns for imbalance check
_MAX_FINDINGS = 8


class PatternDetector:
    """Detect statistical patterns and data-quality anomalies in a DataFrame.

    Parameters
    ----------
    df:
        The DataFrame to analyse.
    profile:
        Output of :meth:`DataProfiler.profile`. Used to read pre-computed
        null percentages for the severity score. Pass ``None`` to skip.
    """

    def __init__(self, df: pd.DataFrame, profile: dict | None = None) -> None:
        self.df = df
        self._profile: dict[str, Any] = profile or {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self) -> dict[str, Any]:
        """Run all detectors and return a structured findings dict.

        Keys
        ----
        outliers            dict  Per numeric column: count, pct, examples.
        high_correlations   list  Pairs with |r| > 0.7, sorted desc by |r|.
        skewed_columns      list  Columns with |skew| > 0.5 + severity label.
        class_imbalance     list  Categorical columns (≤ 20 unique) imbalance stats.
        time_patterns       list  Monthly / day-of-week trends for datetime cols.
        interesting_findings list  Up to 8 plain-English finding strings.
        """
        outliers = self._detect_outliers()
        high_corr = self._detect_high_correlations()
        skewed = self._detect_skewness()
        imbalance = self._detect_class_imbalance()
        time_pats = self._detect_time_patterns()
        findings = self._generate_findings(outliers, high_corr, skewed, imbalance)

        logger.info(
            "PatternDetector: %d outlier cols, %d corr pairs, %d skewed, "
            "%d imbalanced, %d time cols, %d findings",
            len(outliers), len(high_corr), len(skewed),
            sum(1 for r in imbalance if r["is_imbalanced"]),
            len(time_pats), len(findings),
        )
        return {
            "outliers": outliers,
            "high_correlations": high_corr,
            "skewed_columns": skewed,
            "class_imbalance": imbalance,
            "time_patterns": time_pats,
            "interesting_findings": findings,
        }

    def severity_score(self) -> float:
        """Return a 0–10 data-quality score (higher = cleaner data)."""
        score = 10.0
        ov = self._profile.get("overview", {})
        col_profiles = self._profile.get("columns", {})
        n = max(len(self.df), 1)

        # --- Null penalty (up to -3)
        null_pct = ov.get("null_percentage", float(self.df.isnull().mean().mean() * 100))
        score -= min(3.0, null_pct / 10.0)

        # --- Outlier penalty (up to -2)
        outliers = self._detect_outliers()
        if n > 0:
            total_outlier_pct = sum(d["pct"] for d in outliers.values()) / max(len(outliers), 1)
            score -= min(2.0, total_outlier_pct / 10.0)

        # --- Skewness penalty (up to -2)
        skewed = self._detect_skewness()
        severe_count = sum(1 for d in skewed if d["severity"] == "severe")
        moderate_count = sum(1 for d in skewed if d["severity"] == "moderate")
        score -= min(2.0, (severe_count * 0.5 + moderate_count * 0.2))

        # --- Imbalance penalty (up to -2)
        imbalance = self._detect_class_imbalance()
        imbalanced_count = sum(1 for r in imbalance if r["is_imbalanced"])
        score -= min(2.0, imbalanced_count * 0.5)

        # --- High null columns (sparse data, up to -1)
        high_null_cols = sum(
            1 for cp in col_profiles.values() if cp.get("null_pct", 0) > 50
        )
        score -= min(1.0, high_null_cols * 0.25)

        return max(0.0, round(score, 2))

    # ------------------------------------------------------------------
    # Outliers
    # ------------------------------------------------------------------

    def _detect_outliers(self) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        n = max(len(self.df), 1)
        for col in self.df.select_dtypes(include=[np.number]).columns:
            series = self.df[col].dropna()
            if len(series) < 4:
                continue
            q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
            iqr = q3 - q1
            if iqr == 0:
                continue
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            mask = (series < lower) | (series > upper)
            count = int(mask.sum())
            pct = round(count / n * 100, 1)
            if pct > _MAX_OUTLIER_PCT:
                continue
            examples = [
                round(float(v), 4) for v in series[mask].head(3).tolist()
            ]
            result[col] = {"count": count, "pct": pct, "examples": examples}
        return result

    # ------------------------------------------------------------------
    # High correlations
    # ------------------------------------------------------------------

    def _detect_high_correlations(self) -> list[dict[str, Any]]:
        numeric_df = self.df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            return []
        corr_matrix = numeric_df.corr(method="pearson")
        cols = corr_matrix.columns.tolist()
        pairs: list[dict[str, Any]] = []
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = float(corr_matrix.iloc[i, j])
                if not np.isnan(val) and abs(val) > _HIGH_CORR_THRESHOLD:
                    pairs.append({
                        "col_a": cols[i],
                        "col_b": cols[j],
                        "correlation": round(val, 4),
                        "direction": "positive" if val > 0 else "negative",
                    })
        pairs.sort(key=lambda x: -abs(x["correlation"]))
        return pairs

    # ------------------------------------------------------------------
    # Skewness
    # ------------------------------------------------------------------

    def _detect_skewness(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for col in self.df.select_dtypes(include=[np.number]).columns:
            clean = self.df[col].dropna()
            if len(clean) < 3:
                continue
            skew = float(clean.skew())
            abs_skew = abs(skew)
            if abs_skew <= _SKEW_MILD:
                continue
            if abs_skew > _SKEW_SEVERE:
                severity = "severe"
            elif abs_skew > _SKEW_MODERATE:
                severity = "moderate"
            else:
                severity = "mild"
            result.append({
                "column": col,
                "skewness": round(skew, 4),
                "direction": "right" if skew > 0 else "left",
                "severity": severity,
            })
        result.sort(key=lambda x: -abs(x["skewness"]))
        return result

    # ------------------------------------------------------------------
    # Class imbalance
    # ------------------------------------------------------------------

    def _detect_class_imbalance(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        n = max(len(self.df), 1)
        for col in self.df.columns:
            series = self.df[col].dropna()
            nunique = series.nunique()
            if nunique < 2 or nunique > _CAT_MAX_UNIQUE:
                continue
            if pd.api.types.is_numeric_dtype(series) and nunique > 10:
                continue
            counts = series.value_counts()
            majority_class = counts.index[0]
            minority_class = counts.index[-1]
            majority_pct = round(float(counts.iloc[0]) / n * 100, 1)
            minority_pct = round(float(counts.iloc[-1]) / n * 100, 1)
            result.append({
                "column": col,
                "majority_class": str(majority_class),
                "majority_pct": majority_pct,
                "minority_class": str(minority_class),
                "minority_pct": minority_pct,
                "is_imbalanced": majority_pct > _IMBALANCE_THRESHOLD,
            })
        return result

    # ------------------------------------------------------------------
    # Time patterns
    # ------------------------------------------------------------------

    def _detect_time_patterns(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        dt_cols = self.df.select_dtypes(include=["datetime64"]).columns.tolist()
        for col in dt_cols:
            series = pd.to_datetime(self.df[col], errors="coerce").dropna()
            if len(series) < 7:
                continue

            # Monthly breakdown
            monthly = series.dt.to_period("M").value_counts().sort_index()
            if len(monthly) >= 3:
                first_half = monthly.iloc[: len(monthly) // 2].mean()
                second_half = monthly.iloc[len(monthly) // 2 :].mean()
                ratio = second_half / first_half if first_half > 0 else 1.0
                if ratio > 1.1:
                    trend = "increasing"
                elif ratio < 0.9:
                    trend = "decreasing"
                else:
                    trend = "stable"
                peak_period = monthly.idxmax()
                peak_month = int(peak_period.month)
            else:
                trend = "stable"
                peak_month = int(series.dt.month.mode()[0])

            # Day-of-week breakdown
            dow_counts = series.dt.day_name().value_counts()
            peak_dow = str(dow_counts.idxmax())

            result.append({
                "column": col,
                "monthly_trend": trend,
                "peak_month": peak_month,
                "peak_day_of_week": peak_dow,
            })
        return result

    # ------------------------------------------------------------------
    # Interesting findings (plain-English, programmatic)
    # ------------------------------------------------------------------

    def _generate_findings(
        self,
        outliers: dict[str, dict[str, Any]],
        high_corr: list[dict[str, Any]],
        skewed: list[dict[str, Any]],
        imbalance: list[dict[str, Any]],
    ) -> list[str]:
        findings: list[str] = []

        # Outlier findings
        for col, info in sorted(outliers.items(), key=lambda x: -x[1]["pct"]):
            if info["count"] == 0:
                continue
            examples = info["examples"]
            eg_str = ", ".join(str(v) for v in examples[:2])
            snippet = f" (e.g. {eg_str})" if eg_str else ""
            findings.append(
                f"Column '{col}' has {info['pct']}% outliers ({info['count']} rows){snippet}."
            )
            if len(findings) >= _MAX_FINDINGS:
                break

        # Correlation findings
        for pair in high_corr:
            if len(findings) >= _MAX_FINDINGS:
                break
            r = pair["correlation"]
            strength = "very strong" if abs(r) > 0.9 else "strong"
            findings.append(
                f"{strength.capitalize()} {pair['direction']} correlation "
                f"(r={r}) between '{pair['col_a']}' and '{pair['col_b']}' — "
                f"possible redundancy."
            )

        # Skewness findings
        for entry in skewed:
            if len(findings) >= _MAX_FINDINGS:
                break
            if entry["severity"] in {"moderate", "severe"}:
                findings.append(
                    f"Column '{entry['column']}' is {entry['severity']}ly "
                    f"{entry['direction']}-skewed (skewness={entry['skewness']}) "
                    f"— consider a log or Box-Cox transform."
                )

        # Imbalance findings
        for rec in imbalance:
            if len(findings) >= _MAX_FINDINGS:
                break
            if rec["is_imbalanced"]:
                findings.append(
                    f"Column '{rec['column']}' is imbalanced: "
                    f"'{rec['majority_class']}' accounts for {rec['majority_pct']}% of values."
                )

        return findings[:_MAX_FINDINGS]
        return pairs
