"""Visualisation generation — histograms, heatmaps, bar charts saved as PNG."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend; must be set before importing pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class Visualizer:
    """Generate and save EDA plots to disk."""

    def __init__(self, df: pd.DataFrame, output_dir: str = "./outputs") -> None:
        self.df = df
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plot_distributions(self) -> list[str]:
        """Histogram for every numeric column. Returns saved file paths."""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        return [self._histogram(col) for col in numeric_cols]

    def plot_correlation_heatmap(self) -> str:
        """Correlation heatmap for numeric columns. Returns saved file path."""
        numeric_df = self.df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            return ""
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            ax=ax,
        )
        ax.set_title("Correlation Heatmap")
        path = str(self.output_dir / "correlation_heatmap.png")
        fig.savefig(path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        return path

    def plot_missing_heatmap(self) -> str:
        """Missing-value heatmap. Returns saved file path (empty str if no missing)."""
        if self.df.isnull().sum().sum() == 0:
            return ""
        fig, ax = plt.subplots(figsize=(12, 6))
        sns.heatmap(self.df.isnull(), cbar=False, yticklabels=False, ax=ax)
        ax.set_title("Missing Values Heatmap")
        path = str(self.output_dir / "missing_heatmap.png")
        fig.savefig(path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        return path

    def plot_categorical_counts(self) -> list[str]:
        """Bar charts for low-cardinality categorical columns (≤ 30 unique values)."""
        cat_cols = self.df.select_dtypes(exclude=[np.number]).columns.tolist()
        return [
            self._bar_chart(col)
            for col in cat_cols
            if self.df[col].nunique() <= 30
        ]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _histogram(self, col: str) -> str:
        fig, ax = plt.subplots(figsize=(8, 4))
        self.df[col].dropna().plot(kind="hist", bins=30, ax=ax, edgecolor="white")
        ax.set_title(f"Distribution: {col}")
        ax.set_xlabel(col)
        safe_name = col.replace("/", "_").replace(" ", "_")
        path = str(self.output_dir / f"dist_{safe_name}.png")
        fig.savefig(path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        return path

    def _bar_chart(self, col: str) -> str:
        counts = self.df[col].value_counts().head(20)
        fig, ax = plt.subplots(figsize=(8, 4))
        counts.plot(kind="bar", ax=ax)
        ax.set_title(f"Value Counts: {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        plt.xticks(rotation=45, ha="right")
        safe_name = col.replace("/", "_").replace(" ", "_")
        path = str(self.output_dir / f"counts_{safe_name}.png")
        fig.savefig(path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        return path
