"""Data loading utilities — supports CSV, TSV, Excel, JSON, Parquet, Feather."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

_SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xls", ".json"}
_CSV_ENCODINGS = ["utf-8", "latin-1", "cp1252"]


class DataLoader:
    """Load, validate, and sample tabular data files."""

    # ------------------------------------------------------------------
    # load
    # ------------------------------------------------------------------

    def load(self, path: str) -> pd.DataFrame:
        """Load a tabular file into a DataFrame.

        Supported formats: .csv, .tsv, .xlsx / .xls (first sheet), .json (records).
        CSV/TSV encoding is auto-detected by trying utf-8 → latin-1 → cp1252.

        Raises:
            FileNotFoundError: If *path* does not exist.
            ValueError: If the file extension is unsupported.
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        suffix = p.suffix.lower()
        if suffix not in _SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format '{suffix}'. "
                f"Supported extensions: {', '.join(sorted(_SUPPORTED_EXTENSIONS))}"
            )

        logger.info("Loading '%s' (format: %s)", path, suffix)

        if suffix == ".csv":
            return self._read_csv(p, sep=",")
        if suffix == ".tsv":
            return self._read_csv(p, sep="\t")
        if suffix in {".xlsx", ".xls"}:
            return self._read_excel(p)
        # .json
        return self._read_json(p)

    # ------------------------------------------------------------------
    # validate
    # ------------------------------------------------------------------

    def validate(self, df: pd.DataFrame) -> dict[str, Any]:
        """Return a validation summary for *df*.

        Keys
        ----
        row_count          int   – number of rows
        col_count          int   – number of columns
        is_empty           bool  – True when the DataFrame has no rows
        has_duplicate_rows bool  – True when at least one duplicate row exists
        duplicate_row_count int  – number of duplicate rows
        memory_usage_mb    float – resident memory to 2 decimal places
        warnings           list[str] – human-readable data-quality notices
        """
        row_count = len(df)
        col_count = len(df.columns)
        dup_count = int(df.duplicated().sum())
        memory_mb = round(df.memory_usage(deep=True).sum() / 1_000_000, 2)

        warnings: list[str] = []

        if row_count == 0:
            warnings.append("Dataset is empty.")

        if dup_count > 0:
            warnings.append(f"{dup_count} duplicate row(s) detected.")

        if row_count > 10_000:
            warnings.append(
                f"Large dataset: {row_count:,} rows may affect performance."
            )

        for col in df.columns:
            null_pct = df[col].isnull().mean()
            if null_pct > 0.5:
                warnings.append(
                    f"Column '{col}' has {null_pct:.0%} null values."
                )
            if df[col].nunique(dropna=False) <= 1:
                warnings.append(
                    f"Column '{col}' contains only a single distinct value."
                )

        logger.debug("Validation complete: %d rows, %d cols, %d warning(s)",
                     row_count, col_count, len(warnings))

        return {
            "row_count": row_count,
            "col_count": col_count,
            "is_empty": row_count == 0,
            "has_duplicate_rows": dup_count > 0,
            "duplicate_row_count": dup_count,
            "memory_usage_mb": memory_mb,
            "warnings": warnings,
        }

    # ------------------------------------------------------------------
    # sample
    # ------------------------------------------------------------------

    def sample(self, df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
        """Return the first *n* and last *n* rows combined.

        A ``_section`` column is added to label each half as ``"head"``
        or ``"tail"`` so callers can distinguish the two groups.
        """
        head = df.head(n).copy()
        tail = df.tail(n).copy()
        head.insert(0, "_section", "head")
        tail.insert(0, "_section", "tail")
        # Drop duplicates that arise when len(df) <= n (head and tail overlap)
        combined = pd.concat([head, tail]).drop_duplicates()
        logger.debug("sample() produced %d rows (n=%d)", len(combined), n)
        return combined

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _read_csv(self, path: Path, sep: str) -> pd.DataFrame:
        last_exc: Exception | None = None
        for encoding in _CSV_ENCODINGS:
            try:
                df = pd.read_csv(path, sep=sep, encoding=encoding)
                logger.debug("Read CSV with encoding '%s'", encoding)
                return df
            except UnicodeDecodeError as exc:
                logger.debug("Encoding '%s' failed for '%s': %s", encoding, path, exc)
                last_exc = exc
        raise ValueError(
            f"Could not decode '{path}' with any of: {_CSV_ENCODINGS}"
        ) from last_exc

    def _read_excel(self, path: Path) -> pd.DataFrame:
        df = pd.read_excel(path, sheet_name=0)
        logger.debug("Read Excel file '%s' (first sheet)", path)
        return df

    def _read_json(self, path: Path) -> pd.DataFrame:
        df = pd.read_json(path, orient="records")
        logger.debug("Read JSON (records) from '%s'", path)
        return df


# ------------------------------------------------------------------
# Standalone helper
# ------------------------------------------------------------------

def load_dataset(path: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a file and validate it in one call.

    Returns
    -------
    (df, validation_dict)
    """
    loader = DataLoader()
    df = loader.load(path)
    validation = loader.validate(df)
    return df, validation


# ------------------------------------------------------------------
# Legacy thin wrapper kept for backwards-compatibility
# ------------------------------------------------------------------

_LEGACY_READERS: dict[str, Any] = {
    ".csv": pd.read_csv,
    ".tsv": lambda p, **kw: pd.read_csv(p, sep="\t", **kw),
    ".xlsx": pd.read_excel,
    ".xls": pd.read_excel,
    ".json": pd.read_json,
    ".parquet": pd.read_parquet,
    ".feather": pd.read_feather,
}


def load_data(path: str, **kwargs: Any) -> pd.DataFrame:
    """Legacy loader — prefer :class:`DataLoader` for new code.

    Supports .csv, .tsv, .xlsx, .xls, .json, .parquet, .feather.
    Extra *kwargs* are forwarded to the underlying pandas reader.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file extension is not supported.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    suffix = p.suffix.lower()
    reader = _LEGACY_READERS.get(suffix)
    if reader is None:
        raise ValueError(
            f"Unsupported file format '{suffix}'. "
            f"Supported extensions: {', '.join(_LEGACY_READERS)}"
        )
    return reader(p, **kwargs)
