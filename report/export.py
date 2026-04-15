"""Export rendered reports to HTML, PDF (WeasyPrint), and Markdown."""
from __future__ import annotations

import datetime
import logging
import re
from pathlib import Path
from typing import Any

from report.html_builder import HTMLBuilder

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# New Exporter class
# ---------------------------------------------------------------------------

class Exporter:
    """Export an EDA report to HTML, PDF, and Markdown.

    Parameters
    ----------
    html_content:
        Fully rendered HTML string (e.g. from ``HTMLReportBuilder.build()``).
    profile:
        Structured output of ``DataProfiler.profile()``.
    story:
        LLM-generated story text (the value passed to ``HTMLReportBuilder``).
    patterns:
        Structured output of ``PatternDetector.detect()``.
    output_dir:
        Directory where all output files are written.  Created if absent.
    dataset_name:
        Used as a prefix in default filenames and as the report title.
    """

    def __init__(
        self,
        html_content: str,
        profile: dict[str, Any],
        story: str,
        patterns: dict[str, Any],
        output_dir: str,
        dataset_name: str,
    ) -> None:
        self.html_content = html_content
        self.profile = profile
        self.story = story
        self.patterns = patterns
        self.output_dir = output_dir
        self.dataset_name = dataset_name
        self._out = Path(output_dir)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_dir(self) -> None:
        self._out.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _ts() -> str:
        return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    def _safe_name(self) -> str:
        """Return a filesystem-safe version of dataset_name."""
        return re.sub(r"[^\w\-]", "_", self.dataset_name).strip("_") or "dataset"

    def _default_stem(self, ext: str, timestamp: str) -> str:
        return f"{self._safe_name()}_eda_report_{timestamp}.{ext}"

    # ------------------------------------------------------------------
    # Markdown helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _md_table(headers: list[str], rows: list[list[str]]) -> str:
        """Return a GitHub-flavoured Markdown table string."""
        sep = ["-" * max(len(h), 3) for h in headers]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(sep) + " |",
        ]
        for row in rows:
            cells = [str(c).replace("|", "\\|") for c in row]
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def _build_markdown(self) -> str:
        ts_display = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        overview = self.profile.get("overview", {})
        columns: dict[str, Any] = self.profile.get("columns", {})
        warnings: list[dict] = self.profile.get("warnings", [])

        # ---- Executive Summary: first non-empty paragraph from story ----
        paragraphs = [
            p.strip()
            for p in re.split(r"\n{2,}", self.story.strip())
            if p.strip()
        ]
        # Skip lines that are just bold headings (e.g. "**Data Story**")
        real_paras = [
            re.sub(r"\*+", "", p).strip()
            for p in paragraphs
            if len(re.sub(r"[\*\#\n\s]", "", p)) > 40
        ]
        exec_summary = real_paras[0] if real_paras else self.story[:300].strip()

        # ---- Dataset overview table ----
        overview_rows = [
            ["Rows", f"{overview.get('row_count', '?'):,}"],
            ["Columns", str(overview.get("col_count", "?"))],
            ["Missing data", f"{overview.get('null_percentage', 0):.1f}%"],
            ["Duplicate rows", str(overview.get("duplicate_rows", 0))],
            ["Memory", f"{overview.get('memory_mb', '?')} MB"],
        ]
        overview_table = self._md_table(["Metric", "Value"], overview_rows)

        # ---- Column summary table ----
        col_rows: list[list[str]] = []
        for col, meta in columns.items():
            role = meta.get("inferred_role", "?")
            dtype = meta.get("dtype", "?")
            null_pct = f"{meta.get('null_pct', 0):.1f}%"
            # Key stat per role
            key_stat = ""
            if role == "numeric":
                mean = meta.get("mean")
                key_stat = f"mean={mean:.3g}" if mean is not None else ""
            elif role in ("categorical", "boolean"):
                top = meta.get("top_5_values", [])
                key_stat = f"top={top[0][0]!r}" if top else ""
            elif role == "datetime":
                rng = meta.get("range_days")
                key_stat = f"range={rng}d" if rng is not None else ""
            elif role in ("text", "id_like"):
                uc = meta.get("unique_count")
                key_stat = f"unique={uc}" if uc is not None else ""
            col_rows.append([f"`{col}`", dtype, role, null_pct, key_stat])
        col_table = self._md_table(
            ["Column", "Type", "Role", "Null %", "Key Stat"], col_rows
        )

        # ---- Key findings ----
        findings = self.patterns.get("interesting_findings", [])
        findings_md = (
            "\n".join(f"- {f}" for f in findings)
            if findings
            else "_No notable findings detected._"
        )

        # ---- Full story (strip section headers, keep prose + bullets) ----
        story_clean = re.sub(r"\*{1,2}([^\*]+)\*{1,2}", r"\1", self.story)
        story_md = story_clean.strip()

        # ---- Warnings table ----
        if warnings:
            warn_rows = [
                [
                    w.get("column", ""),
                    w.get("issue", ""),
                    w.get("severity", "").upper(),
                ]
                for w in warnings
            ]
            warnings_md = self._md_table(["Column", "Issue", "Severity"], warn_rows)
        else:
            warnings_md = "_No data quality warnings._"

        lines = [
            f"# EDA Report: {self.dataset_name}",
            "",
            f"## Executive Summary",
            "",
            exec_summary,
            "",
            "## Dataset Overview",
            "",
            overview_table,
            "",
            "## Column Summary",
            "",
            col_table,
            "",
            "## Key Findings",
            "",
            findings_md,
            "",
            "## Data Story",
            "",
            story_md,
            "",
            "## Data Quality Warnings",
            "",
            warnings_md,
            "",
            "---",
            f"_Generated at {ts_display} · Powered by Ollama + local LLM_",
        ]
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Public export methods
    # ------------------------------------------------------------------

    def to_html(self, filename: str | None = None) -> str:
        """Save ``html_content`` to a file and return the absolute path.

        Parameters
        ----------
        filename:
            Target filename (basename only).  Defaults to
            ``{dataset_name}_eda_report_{timestamp}.html``.
        """
        self._ensure_dir()
        fname = filename or self._default_stem("html", self._ts())
        path = self._out / fname
        path.write_text(self.html_content, encoding="utf-8")
        return str(path)

    def to_pdf(self, filename: str | None = None) -> str | None:
        """Convert ``html_content`` to PDF via WeasyPrint.

        Returns the absolute path on success, or ``None`` if WeasyPrint is not
        installed (a warning is logged rather than raising).

        Parameters
        ----------
        filename:
            Target filename (basename only).  Defaults to
            ``{dataset_name}_eda_report_{timestamp}.pdf``.
        """
        try:
            from weasyprint import HTML as WeasyHTML  # type: ignore[import]
        except (ImportError, OSError, Exception):
            logger.warning(
                "WeasyPrint could not load its native libraries — PDF export skipped. "
                "On Windows, install the GTK runtime from https://github.com/tschoonj/GTK-for-Windows-Runtime-Environment-Installer "
                "or use the HTML/Markdown report instead."
            )
            return None

        self._ensure_dir()
        fname = filename or self._default_stem("pdf", self._ts())
        path = self._out / fname
        try:
            WeasyHTML(string=self.html_content).write_pdf(str(path))
        except Exception as exc:
            logger.warning("PDF generation failed (%s) — skipping.", exc)
            return None
        return str(path)

    def to_markdown(self, filename: str | None = None) -> str:
        """Build and save a Markdown report, returning the absolute path.

        Parameters
        ----------
        filename:
            Target filename (basename only).  Defaults to
            ``{dataset_name}_eda_report_{timestamp}.md``.
        """
        self._ensure_dir()
        fname = filename or self._default_stem("md", self._ts())
        path = self._out / fname
        path.write_text(self._build_markdown(), encoding="utf-8")
        return str(path)

    def export_all(self) -> dict[str, str | None]:
        """Export to HTML, PDF, and Markdown in one call.

        Returns
        -------
        dict with keys ``"html"``, ``"pdf"``, ``"markdown"``.
        ``"pdf"`` is ``None`` when WeasyPrint is unavailable.
        """
        ts = self._ts()
        html_path = self.to_html(self._default_stem("html", ts))
        pdf_path = self.to_pdf(self._default_stem("pdf", ts))
        md_path = self.to_markdown(self._default_stem("md", ts))
        return {"html": html_path, "pdf": pdf_path, "markdown": md_path}


# ---------------------------------------------------------------------------
# Legacy module-level functions (kept for app.py backward compatibility)
# ---------------------------------------------------------------------------

def export_html(builder: HTMLBuilder, output_dir: str = "./outputs") -> str:
    """Render and write the HTML report. Returns the saved file path."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "eda_report.html"
    path.write_text(builder.render(), encoding="utf-8")
    return str(path)


def export_pdf(html_path: str, output_dir: str = "./outputs") -> str:
    """Convert an HTML report to PDF using WeasyPrint. Returns the PDF path."""
    try:
        from weasyprint import HTML  # type: ignore[import]
    except ImportError as exc:
        raise RuntimeError(
            "weasyprint is required for PDF export. "
            "Install it with: pip install weasyprint"
        ) from exc

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pdf_path = out / "eda_report.pdf"
    HTML(filename=html_path).write_pdf(str(pdf_path))
    return str(pdf_path)


def export_report(
    builder: HTMLBuilder,
    output_dir: str = "./outputs",
    pdf: bool = False,
) -> str:
    """Export the report. Returns path to the primary output file (HTML or PDF)."""
    html_path = export_html(builder, output_dir)
    if pdf:
        return export_pdf(html_path, output_dir)
    return html_path
