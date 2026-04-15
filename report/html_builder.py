"""HTML report renderer — Jinja2 template + in-memory rendering."""
from __future__ import annotations

import base64
import datetime
import mimetypes
import re
from pathlib import Path
from typing import Any

from jinja2 import BaseLoader, Environment

_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>EDA Report — Auto EDA Storyteller</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; }
    body {
      font-family: 'Segoe UI', Arial, sans-serif;
      margin: 0; padding: 2rem;
      background: #f3f4f6; color: #1f2937;
    }
    .container { max-width: 1100px; margin: 0 auto; }
    h1 { color: #1d4ed8; border-bottom: 3px solid #1d4ed8; padding-bottom: .5rem; }
    h2 { color: #374151; margin-top: 2.5rem; border-left: 4px solid #1d4ed8; padding-left: .6rem; }
    table { border-collapse: collapse; width: 100%; margin: 1rem 0; background: #fff;
            border-radius: .5rem; overflow: hidden; box-shadow: 0 1px 4px rgba(0,0,0,.08); }
    th { background: #1d4ed8; color: #fff; padding: .6rem 1rem; text-align: left; font-size: .9rem; }
    td { padding: .45rem 1rem; border-bottom: 1px solid #e5e7eb; font-size: .9rem; }
    tr:last-child td { border-bottom: none; }
    tr:nth-child(even) td { background: #f9fafb; }
    .narrative {
      background: #eff6ff; border-left: 5px solid #3b82f6;
      padding: 1.2rem 1.5rem; border-radius: .4rem;
      white-space: pre-wrap; line-height: 1.7;
    }
    .badge {
      display: inline-block; padding: .15rem .55rem;
      border-radius: 9999px; font-size: .78rem; font-weight: 600;
    }
    .badge-danger  { background: #fee2e2; color: #991b1b; }
    .badge-warning { background: #fef3c7; color: #92400e; }
    .badge-ok      { background: #d1fae5; color: #065f46; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(460px, 1fr));
      gap: 1.5rem; margin-top: 1rem;
    }
    .chart-card {
      background: #fff; border-radius: .5rem;
      box-shadow: 0 1px 4px rgba(0,0,0,.1); padding: .75rem;
    }
    .chart-card img { width: 100%; height: auto; border-radius: .25rem; }
    footer { margin-top: 3rem; font-size: .8rem; color: #9ca3af; text-align: center; }
  </style>
</head>
<body>
<div class="container">
  <h1>&#128202; Auto EDA Storyteller — Report</h1>

  <h2>AI Narrative</h2>
  <div class="narrative">{{ narrative }}</div>

  <h2>Dataset Overview</h2>
  <table>
    <tr><th>Metric</th><th>Value</th></tr>
    <tr><td>Rows</td><td>{{ profile.shape[0] }}</td></tr>
    <tr><td>Columns</td><td>{{ profile.shape[1] }}</td></tr>
    <tr><td>Duplicate rows</td><td>{{ profile.duplicates }}</td></tr>
    <tr><td>Memory usage</td><td>{{ profile.memory_usage_mb }} MB</td></tr>
    <tr><td>Numeric columns</td><td>{{ profile.numeric_columns | join(', ') or '—' }}</td></tr>
    <tr><td>Categorical columns</td><td>{{ profile.categorical_columns | join(', ') or '—' }}</td></tr>
  </table>

  <h2>Schema &amp; Column Roles</h2>
  <p><strong>Problem type hint:</strong> {{ schema.problem_type_hint }}<br>
  <strong>Dataset:</strong> {{ schema.dataset_description }}</p>
  {% if schema.target_column_candidates %}
  <p><strong>Target column candidates:</strong>
    {{ schema.target_column_candidates | join(', ') }}</p>
  {% endif %}
  <table>
    <tr><th>Column</th><th>Role</th></tr>
    {% for col, role in schema.column_roles.items() %}
    <tr><td>{{ col }}</td><td>{{ role }}</td></tr>
    {% endfor %}
  </table>

  <h2>Missing Data</h2>
  {% set has_missing = profile.missing.values() | selectattr("__gt__", 0) | list %}
  {% if not has_missing %}
  <p>&#10003; No missing values detected.</p>
  {% else %}
  <table>
    <tr><th>Column</th><th>Missing count</th><th>Missing %</th></tr>
    {% for col, cnt in profile.missing.items() %}
    {% if cnt > 0 %}
    <tr>
      <td>{{ col }}</td>
      <td>{{ cnt }}</td>
      <td>
        <span class="badge
          {%- if profile.missing_pct[col] > 20 %} badge-danger
          {%- elif profile.missing_pct[col] > 5 %} badge-warning
          {%- else %} badge-ok{%- endif %}">
          {{ profile.missing_pct[col] }}%
        </span>
      </td>
    </tr>
    {% endif %}
    {% endfor %}
  </table>
  {% endif %}

  <h2>Patterns Detected</h2>
  <table>
    <tr><th>Pattern</th><th>Columns / Values</th></tr>
    <tr><td>Constant columns</td>
        <td>{{ patterns.constant_columns | join(', ') or '—' }}</td></tr>
    <tr><td>Nearly-constant columns (≥ 95 %)</td>
        <td>{{ patterns.nearly_constant_columns | join(', ') or '—' }}</td></tr>
    <tr><td>High-cardinality columns</td>
        <td>{{ patterns.high_cardinality | join(', ') or '—' }}</td></tr>
    <tr><td>Highly skewed columns (|skew| &gt; 1)</td>
        <td>{{ patterns.skewness | dictsort | map(attribute=0) | join(', ') or '—' }}</td></tr>
    <tr><td>High-correlation pairs (|r| ≥ 0.9)</td>
        <td>
          {% if patterns.high_correlation_pairs %}
            {% for a, b, r in patterns.high_correlation_pairs %}
              {{ a }} ↔ {{ b }} ({{ r }}){% if not loop.last %}, {% endif %}
            {% endfor %}
          {% else %}—{% endif %}
        </td></tr>
  </table>

  <h2>Outlier Counts (IQR method)</h2>
  {% set outlier_cols = patterns.outliers.items() | selectattr(1, "gt", 0) | list %}
  {% if not outlier_cols %}
  <p>&#10003; No IQR outliers detected in any numeric column.</p>
  {% else %}
  <table>
    <tr><th>Column</th><th>Outlier count</th></tr>
    {% for col, cnt in patterns.outliers.items() %}
    {% if cnt > 0 %}
    <tr><td>{{ col }}</td><td>{{ cnt }}</td></tr>
    {% endif %}
    {% endfor %}
  </table>
  {% endif %}

  {% if image_paths %}
  <h2>Visualisations</h2>
  <div class="grid">
    {% for path in image_paths %}
    <div class="chart-card">
      <img src="{{ path }}" alt="chart">
    </div>
    {% endfor %}
  </div>
  {% endif %}

  <footer>Generated by Auto EDA Storyteller</footer>
</div>
</body>
</html>
"""


class HTMLBuilder:
    """Render an EDA HTML report from profiling and pattern data."""

    def __init__(
        self,
        profile: dict[str, Any],
        patterns: dict[str, Any],
        schema: dict[str, Any],
        narrative: str,
        image_paths: list[str] | None = None,
    ) -> None:
        self.profile = profile
        self.patterns = patterns
        self.schema = schema
        self.narrative = narrative
        self.image_paths = image_paths or []

    def render(self) -> str:
        """Return the rendered HTML string."""
        env = Environment(loader=BaseLoader(), autoescape=False)
        template = env.from_string(_TEMPLATE)
        return template.render(
            profile=self.profile,
            patterns=self.patterns,
            schema=self.schema,
            narrative=self.narrative,
            image_paths=self.image_paths,
        )


# ---------------------------------------------------------------------------
# New self-contained HTML report builder
# ---------------------------------------------------------------------------

_REPORT_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>EDA Report \u2014 {{ dataset_name }}</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto,
                   'Helvetica Neue', Arial, sans-serif;
      font-size: 15px; line-height: 1.6;
      background: #ffffff; color: #1f2937;
    }
    .container { max-width: 1100px; margin: 0 auto; padding: 0 2rem 4rem; }

    /* ---- Header ---- */
    .rpt-header {
      background: #1a1a2e; color: #fff;
      padding: 2.5rem 2rem 2rem;
    }
    .rpt-header .inner { max-width: 1100px; margin: 0 auto; }
    .rpt-header h1 {
      font-size: 1.75rem; font-weight: 700;
      letter-spacing: -0.02em; margin-bottom: 0.3rem;
    }
    .rpt-meta { font-size: 0.82rem; opacity: 0.65; margin-bottom: 1.25rem; }
    .hdr-stats { display: flex; gap: 2.5rem; flex-wrap: wrap; }
    .hdr-stat .val {
      font-size: 1.55rem; font-weight: 700; color: #60a5fa; display: block;
    }
    .hdr-stat .lbl {
      font-size: 0.7rem; opacity: 0.65;
      text-transform: uppercase; letter-spacing: 0.06em;
    }
    .quality-badge {
      display: inline-flex; align-items: center; gap: 0.35rem;
      padding: 0.25rem 0.85rem; border-radius: 9999px;
      font-size: 0.82rem; font-weight: 700; margin-top: 1rem;
    }
    .q-green  { background: #dcfce7; color: #15803d; }
    .q-orange { background: #ffedd5; color: #c2410c; }
    .q-red    { background: #fee2e2; color: #b91c1c; }

    /* ---- Section headings ---- */
    h2 {
      font-size: 1.15rem; font-weight: 700; color: #1a1a2e;
      border-left: 4px solid #16213e; padding-left: 0.7rem;
      margin: 2.5rem 0 1rem;
    }
    h3 { font-size: 0.95rem; color: #475569; font-weight: 600; margin-bottom: 0.6rem; }

    /* ---- Executive summary card ---- */
    .exec-card {
      background: #eff6ff; border: 1px solid #bfdbfe;
      border-left: 5px solid #3b82f6; border-radius: 0.5rem;
      padding: 1.4rem 1.75rem; margin: 1.75rem 0 0.5rem;
      line-height: 1.8;
    }
    .exec-label {
      font-size: 0.68rem; font-weight: 700; text-transform: uppercase;
      letter-spacing: 0.12em; color: #3b82f6; margin-bottom: 0.5rem;
    }
    .exec-card p { color: #1e3a5f; }

    /* ---- Metric cards ---- */
    .metric-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
      gap: 1rem; margin: 0.5rem 0 1rem;
    }
    .metric-card {
      background: #f8fafc; border: 1px solid #e2e8f0;
      border-top: 3px solid #16213e; border-radius: 0.5rem;
      padding: 1.2rem 1.4rem;
    }
    .metric-card .val {
      font-size: 1.9rem; font-weight: 700; color: #1a1a2e; line-height: 1;
    }
    .metric-card .lbl {
      font-size: 0.75rem; color: #64748b; margin-top: 0.35rem;
      text-transform: uppercase; letter-spacing: 0.05em;
    }

    /* ---- Column table ---- */
    .data-table {
      width: 100%; border-collapse: collapse;
      font-size: 0.865rem; border: 1px solid #e2e8f0;
      border-radius: 0.5rem; overflow: hidden;
    }
    .data-table thead th {
      background: #1a1a2e; color: #fff;
      padding: 0.6rem 0.9rem; text-align: left;
      font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.06em;
      font-weight: 600;
    }
    .data-table tbody td {
      padding: 0.5rem 0.9rem;
      border-bottom: 1px solid #f1f5f9; color: #374151;
      vertical-align: middle;
    }
    .data-table tbody tr:last-child td { border-bottom: none; }
    .data-table tbody tr:hover td { background: #f8fafc; }
    code.col-name {
      font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
      font-size: 0.8rem; background: #f1f5f9;
      padding: 0.1rem 0.35rem; border-radius: 0.2rem;
    }
    .role-badge {
      display: inline-block; padding: 0.12rem 0.45rem;
      border-radius: 0.25rem; font-size: 0.72rem; font-weight: 600;
    }
    .r-numeric     { background: #dbeafe; color: #1d4ed8; }
    .r-categorical { background: #fce7f3; color: #9d174d; }
    .r-datetime    { background: #d1fae5; color: #065f46; }
    .r-text        { background: #fef3c7; color: #92400e; }
    .r-boolean     { background: #ede9fe; color: #5b21b6; }
    .r-id_like     { background: #f1f5f9; color: #475569; }
    .r-default     { background: #f1f5f9; color: #475569; }
    .qdot {
      display: inline-block; width: 9px; height: 9px;
      border-radius: 50%; vertical-align: middle;
    }
    .qdot-green  { background: #10b981; }
    .qdot-yellow { background: #f59e0b; }
    .qdot-red    { background: #ef4444; }

    /* ---- Findings ---- */
    .findings-list { list-style: none; padding: 0; }
    .findings-list li {
      display: flex; align-items: flex-start; gap: 0.65rem;
      padding: 0.7rem 1rem;
      background: #f8fafc; border: 1px solid #e2e8f0;
      border-radius: 0.4rem; margin-bottom: 0.45rem;
      font-size: 0.88rem; line-height: 1.5;
    }
    .findings-list li .icon { color: #16213e; flex-shrink: 0; font-style: normal; }

    /* ---- Plot gallery ---- */
    .plot-group { margin-bottom: 2rem; }
    .plot-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(440px, 1fr));
      gap: 1rem;
    }
    .plot-card {
      background: #fff; border: 1px solid #e2e8f0;
      border-radius: 0.5rem; overflow: hidden;
      box-shadow: 0 1px 3px rgba(0,0,0,.06);
    }
    .plot-card img { width: 100%; height: auto; display: block; }

    /* ---- Story / insights ---- */
    .story-section p {
      margin-bottom: 1.15rem; line-height: 1.85; color: #374151;
    }
    .bullet-list { list-style: none; padding: 0; }
    .bullet-list.green li {
      padding: 0.8rem 1.2rem;
      background: #f0fdf4; border-left: 4px solid #10b981;
      border-radius: 0.4rem; margin-bottom: 0.55rem;
      font-size: 0.88rem; line-height: 1.6;
    }
    .bullet-list.blue li {
      padding: 0.8rem 1.2rem;
      background: #eff6ff; border-left: 4px solid #3b82f6;
      border-radius: 0.4rem; margin-bottom: 0.55rem;
      font-size: 0.88rem; line-height: 1.6;
    }

    /* ---- Footer ---- */
    .rpt-footer {
      margin-top: 4rem; padding: 1.25rem 0;
      border-top: 1px solid #e2e8f0;
      text-align: center; font-size: 0.78rem; color: #9ca3af;
    }

    /* ---- Print ---- */
    @media print {
      body { font-size: 11pt; background: #fff; }
      .rpt-header {
        background: #1a1a2e !important;
        -webkit-print-color-adjust: exact;
        print-color-adjust: exact;
      }
      .metric-grid { grid-template-columns: repeat(4, 1fr); }
      .plot-grid { grid-template-columns: 1fr 1fr; }
      .plot-card, .metric-card { break-inside: avoid; }
      .data-table { break-inside: auto; }
      .data-table thead { display: table-header-group; }
      .data-table tr { break-inside: avoid; }
      h2 { break-after: avoid; }
      .container { padding: 0 1rem 2rem; }
    }
  </style>
</head>
<body>

<header class="rpt-header">
  <div class="inner">
    <h1>&#128202; {{ dataset_name }}</h1>
    <div class="rpt-meta">EDA Report &nbsp;&#183;&nbsp; Generated {{ generated_at }}</div>
    <div class="hdr-stats">
      <div class="hdr-stat">
        <span class="val">{{ rows_fmt }}</span>
        <span class="lbl">Rows</span>
      </div>
      <div class="hdr-stat">
        <span class="val">{{ col_count }}</span>
        <span class="lbl">Columns</span>
      </div>
      <div class="hdr-stat">
        <span class="val">{{ null_pct_fmt }}%</span>
        <span class="lbl">Missing data</span>
      </div>
    </div>
    <span class="quality-badge q-{{ quality_color }}">
      &#9679; {{ quality_score }}/10 &nbsp;data quality
    </span>
  </div>
</header>

<div class="container">

  {# ---- Executive Summary ---- #}
  {% if executive_summary %}
  <div class="exec-card">
    <div class="exec-label">Executive Summary</div>
    <p>{{ executive_summary }}</p>
  </div>
  {% endif %}

  {# ---- Overview metric cards ---- #}
  <h2>Overview</h2>
  <div class="metric-grid">
    <div class="metric-card">
      <div class="val">{{ rows_fmt }}</div>
      <div class="lbl">Total Rows</div>
    </div>
    <div class="metric-card">
      <div class="val">{{ col_count }}</div>
      <div class="lbl">Columns</div>
    </div>
    <div class="metric-card">
      <div class="val">{{ null_pct_fmt }}%</div>
      <div class="lbl">Missing Data</div>
    </div>
    <div class="metric-card">
      <div class="val">{{ duplicate_rows }}</div>
      <div class="lbl">Duplicate Rows</div>
    </div>
  </div>

  {# ---- Column Details ---- #}
  <h2>Column Details</h2>
  <table class="data-table">
    <thead>
      <tr>
        <th>Column</th>
        <th>Type</th>
        <th>Role</th>
        <th>Null %</th>
        <th>Key Stat</th>
        <th style="text-align:center">Quality</th>
      </tr>
    </thead>
    <tbody>
      {% for row in column_rows %}
      <tr>
        <td><code class="col-name">{{ row.name }}</code></td>
        <td style="color:#64748b;font-size:0.8rem;">{{ row.dtype }}</td>
        <td><span class="role-badge r-{{ row.role_css }}">{{ row.role }}</span></td>
        <td>{{ row.null_pct_fmt }}</td>
        <td style="max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
            title="{{ row.key_stat }}">{{ row.key_stat }}</td>
        <td style="text-align:center">
          <span class="qdot qdot-{{ row.qdot }}" title="{{ row.qdot_label }}"></span>
        </td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  {# ---- Key Findings ---- #}
  {% if findings %}
  <h2>Key Findings</h2>
  <ul class="findings-list">
    {% for f in findings %}
    <li><em class="icon">&#9670;</em> {{ f }}</li>
    {% endfor %}
  </ul>
  {% endif %}

  {# ---- Visualizations ---- #}
  {% if plot_groups %}
  <h2>Visualizations</h2>
  {% for group in plot_groups %}
  <div class="plot-group">
    {% if group.name %}<h3>{{ group.name }}</h3>{% endif %}
    <div class="plot-grid">
      {% for plot in group.plots %}
      <div class="plot-card">
        <img src="{{ plot.src }}" alt="{{ plot.label }}" loading="lazy">
      </div>
      {% endfor %}
    </div>
  </div>
  {% endfor %}
  {% endif %}

  {# ---- Data Story ---- #}
  {% if story_paragraphs %}
  <h2>Data Story</h2>
  <div class="story-section">
    {% for para in story_paragraphs %}
    <p>{{ para }}</p>
    {% endfor %}
  </div>
  {% endif %}

  {# ---- Business Insights ---- #}
  {% if insight_bullets %}
  <h2>Key Business Insights</h2>
  <ul class="bullet-list green">
    {% for item in insight_bullets %}
    <li>{{ item }}</li>
    {% endfor %}
  </ul>
  {% endif %}

  {# ---- Recommended Next Steps ---- #}
  {% if next_steps %}
  <h2>Recommended Next Steps</h2>
  <ul class="bullet-list blue">
    {% for step in next_steps %}
    <li>{{ step }}</li>
    {% endfor %}
  </ul>
  {% endif %}

  <footer class="rpt-footer">
    Generated by <strong>Auto EDA Storyteller</strong>
    &nbsp;&#183;&nbsp; {{ generated_at }}
  </footer>

</div>
</body>
</html>
"""


class HTMLReportBuilder:
    """Build a self-contained, professional HTML EDA report.

    All images are base64-encoded inline so the output is a single file with
    no external dependencies.

    Parameters
    ----------
    profile:
        Structured output of ``DataProfiler.profile()``.
    schema:
        Structured output of ``SchemaInferrer.infer()``.
    patterns:
        Structured output of ``PatternDetector.detect()``.
    story:
        Multi-section story text returned by the LLM via
        ``PromptBuilder.build_story_prompt()``.
    executive_summary:
        One-paragraph summary returned by the LLM via
        ``PromptBuilder.build_executive_summary_prompt()``.
    plot_paths:
        Dict mapping category names to lists of image file paths, e.g.
        ``{"Distributions": ["path/a.png"], "Correlations": ["path/b.png"]}``.
        A flat list is also accepted (all images placed under one group).
    output_dir:
        Directory where :meth:`save` writes the HTML file.
    """

    def __init__(
        self,
        profile: dict[str, Any],
        schema: dict[str, Any],
        patterns: dict[str, Any],
        story: str,
        executive_summary: str,
        plot_paths: dict[str, list[str]] | list[str],
        output_dir: str,
    ) -> None:
        self.profile = profile
        self.schema = schema
        self.patterns = patterns
        self.story = story
        self.executive_summary = executive_summary
        self.plot_paths = plot_paths
        self.output_dir = output_dir

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_quality_score(self) -> float:
        """Compute a 0-10 data-quality score from profile and patterns."""
        overview = self.profile.get("overview", {})
        score = 10.0

        # Penalise for overall null rate (up to -3 points)
        null_pct = overview.get("null_percentage", 0)
        score -= min(null_pct / 10.0, 3.0)

        # Penalise for columns with heavy outlier contamination
        for info in self.patterns.get("outliers", {}).values():
            if info.get("pct", 0) > 10:
                score -= 0.4

        # Penalise for severely skewed columns
        for s in self.patterns.get("skewed_columns", []):
            severity = s.get("severity", "")
            if severity == "severe":
                score -= 0.3
            elif severity == "moderate":
                score -= 0.15

        # Penalise for profiler warnings
        for w in self.profile.get("warnings", []):
            sev = w.get("severity", "")
            if sev == "high":
                score -= 0.5
            elif sev == "medium":
                score -= 0.2

        return round(max(0.0, min(10.0, score)), 1)

    def _encode_image(self, path: str) -> str:
        """Return a base64 data URI for *path*, or '' if unreadable."""
        try:
            mime, _ = mimetypes.guess_type(path)
            mime = mime or "image/png"
            data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
            return f"data:{mime};base64,{data}"
        except (OSError, ValueError):
            return ""

    def _build_plot_groups(self) -> list[dict[str, Any]]:
        """Return a list of ``{name, plots}`` dicts with base64-encoded images."""
        raw: dict[str, list[str]]
        if isinstance(self.plot_paths, dict):
            raw = {
                k: ([v] if isinstance(v, str) else list(v))
                for k, v in self.plot_paths.items()
            }
        else:
            raw = {"Visualizations": list(self.plot_paths)}

        groups: list[dict[str, Any]] = []
        for name, paths in raw.items():
            plots = []
            for p in paths:
                src = self._encode_image(p)
                if src:
                    label = Path(p).stem.replace("_", " ").title()
                    plots.append({"src": src, "label": label})
            if plots:
                groups.append({"name": name, "plots": plots})
        return groups

    def _parse_story(
        self,
    ) -> tuple[list[str], list[str], list[str]]:
        """Split the LLM story into (paragraphs, insight_bullets, next_steps)."""
        text = self.story.strip()

        # ---- Split at section markers produced by build_story_prompt ----
        insight_re = re.compile(
            r"\n+\s*\*{0,2}key\s+business\s+insight[s]?\*{0,2}\s*"
            r"(?:\(.*?\))?\s*\n+",
            re.IGNORECASE,
        )
        next_step_re = re.compile(
            r"\n+\s*\*{0,2}recommended\s+next\s+step[s]?\*{0,2}\s*"
            r"(?:\(.*?\))?\s*\n+",
            re.IGNORECASE,
        )

        insight_parts = insight_re.split(text, maxsplit=1)
        story_raw = insight_parts[0]
        after_insights = insight_parts[1] if len(insight_parts) > 1 else ""

        next_parts = next_step_re.split(after_insights, maxsplit=1)
        insights_raw = next_parts[0]
        next_raw = next_parts[1] if len(next_parts) > 1 else ""

        # ---- Story paragraphs ----
        # Strip leading "**Data Story**" header
        story_raw = re.sub(
            r"^\s*\*{0,2}data\s+story\*{0,2}\s*(?:\(.*?\))?\s*\n+",
            "", story_raw, flags=re.IGNORECASE,
        ).strip()
        paragraphs: list[str] = []
        for block in re.split(r"\n{2,}", story_raw):
            block = re.sub(r"\*+", "", block).strip()
            # Skip lines that are just headings (short, all-caps, or bold)
            if block and len(block) > 40 and not re.match(r'^[A-Z\s\-:]{4,}$', block):
                paragraphs.append(block)

        # ---- Bullet extractor ----
        def _bullets(raw: str) -> list[str]:
            result: list[str] = []
            for line in raw.splitlines():
                line = line.strip()
                m = re.match(r'^[\-\*\u2022\u2013\u2014]\s+(.+)', line)
                if not m:
                    m = re.match(r'^\d+[\.)\-]\s+(.+)', line)
                if m:
                    cleaned = re.sub(r'\*+', '', m.group(1)).strip()
                    if cleaned and len(cleaned) > 8:
                        result.append(cleaned)
            return result

        insights = _bullets(insights_raw)
        next_steps = _bullets(next_raw)

        # Fallback: if story had no section markers, extract all bullets
        if not insights:
            all_bullets = _bullets(text)
            insights = all_bullets[:3]
            next_steps = all_bullets[3:5] if len(all_bullets) > 3 else []

        return paragraphs, insights, next_steps

    def _build_column_rows(self) -> list[dict[str, Any]]:
        """Return per-column summary dicts for the details table."""
        columns: dict[str, Any] = self.profile.get("columns", {})
        rows: list[dict[str, Any]] = []
        for col, meta in columns.items():
            role = meta.get("inferred_role", "unknown")
            null_pct: float = meta.get("null_pct", 0.0)

            # Role CSS class (maps to .r-<x> in CSS)
            role_css = role if role in (
                "numeric", "categorical", "datetime", "text", "boolean", "id_like"
            ) else "default"

            # Key stat
            key_stat = ""
            if role == "numeric":
                mean = meta.get("mean")
                key_stat = f"mean={mean:.3g}" if mean is not None else ""
            elif role in ("categorical", "boolean"):
                top = meta.get("top_5_values", [])
                if top:
                    key_stat = f"top={top[0][0]!r} ({top[0][1]})"
            elif role == "datetime":
                rng = meta.get("range_days")
                key_stat = f"range={rng}d" if rng is not None else ""
            elif role == "text":
                uc = meta.get("unique_count")
                key_stat = f"unique={uc}" if uc is not None else ""
            elif role == "id_like":
                uc = meta.get("unique_count")
                key_stat = f"unique={uc}" if uc is not None else ""

            # Quality dot
            if null_pct >= 20:
                qdot, qdot_label = "red", f"{null_pct:.1f}% missing — poor"
            elif null_pct >= 5:
                qdot, qdot_label = "yellow", f"{null_pct:.1f}% missing — fair"
            else:
                qdot, qdot_label = "green", "Good quality"

            rows.append({
                "name": col,
                "dtype": meta.get("dtype", "?"),
                "role": role,
                "role_css": role_css,
                "null_pct_fmt": f"{null_pct:.1f}%",
                "key_stat": key_stat,
                "qdot": qdot,
                "qdot_label": qdot_label,
            })
        return rows

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build(self) -> str:
        """Render and return the complete HTML report as a string."""
        overview = self.profile.get("overview", {})
        quality_score = self._compute_quality_score()
        quality_color = (
            "green" if quality_score >= 7
            else "orange" if quality_score >= 4
            else "red"
        )

        story_paragraphs, insight_bullets, next_steps = self._parse_story()

        # Dataset name: try schema description or fall back to generic
        dataset_desc = self.schema.get("dataset_description", "")
        first_sentence = dataset_desc.split(".")[0].strip() if dataset_desc else ""
        dataset_name = first_sentence if 0 < len(first_sentence) <= 80 else "EDA Analysis"

        context: dict[str, Any] = {
            "dataset_name": dataset_name,
            "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "rows_fmt": f"{overview.get('row_count', 0):,}",
            "col_count": overview.get("col_count", 0),
            "null_pct_fmt": f"{overview.get('null_percentage', 0):.1f}",
            "duplicate_rows": f"{overview.get('duplicate_rows', 0):,}",
            "quality_score": quality_score,
            "quality_color": quality_color,
            "executive_summary": self.executive_summary,
            "column_rows": self._build_column_rows(),
            "findings": self.patterns.get("interesting_findings", []),
            "plot_groups": self._build_plot_groups(),
            "story_paragraphs": story_paragraphs,
            "insight_bullets": insight_bullets,
            "next_steps": next_steps,
        }

        env = Environment(loader=BaseLoader(), autoescape=False)
        return env.from_string(_REPORT_TEMPLATE).render(**context)

    def save(self, filename: str | None = None) -> str:
        """Save the HTML report to *output_dir* and return the file path.

        Parameters
        ----------
        filename:
            Output file name (without directory). Defaults to
            ``eda_report_<timestamp>.html``.

        Returns
        -------
        str
            Absolute path of the saved file.
        """
        if filename is None:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"eda_report_{ts}.html"

        out_dir = Path(self.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / filename
        out_path.write_text(self.build(), encoding="utf-8")
        return str(out_path)
