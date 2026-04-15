"""Auto EDA Storyteller — CLI entry point."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich import box

import config
from eda.pattern_detector import PatternDetector
from eda.profiler import DataProfiler
from eda.schema_inferrer import SchemaInferrer
from eda.visualizer import Visualizer
from llm.ollama_client import OllamaClient, check_ollama_setup
from llm.prompt_builder import PromptBuilder
from report.export import Exporter, export_report
from report.html_builder import HTMLBuilder, HTMLReportBuilder
from utils.data_loader import DataLoader, load_data

console = Console()

_STEP_FMT = "[bold cyan]{step}[/bold cyan] [dim]{label}[/dim]"

_OLLAMA_WARN = (
    "[bold yellow]Ollama is not reachable.[/bold yellow]\n\n"
    "Story generation will be skipped.  To enable AI insights:\n"
    "  1. Install Ollama: [link=https://ollama.com/download]https://ollama.com/download[/link]\n"
    "  2. Start the server:  [bold]ollama serve[/bold]\n"
    "  3. Pull a model:      [bold]ollama pull llama3[/bold]\n"
    "Then re-run [bold]app.py analyze[/bold]."
)


# ---------------------------------------------------------------------------
# Helpers shared across commands
# ---------------------------------------------------------------------------

def _make_progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=28),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    )


def _build_compat_dicts(profile: dict, patterns: dict, df) -> tuple[dict, dict]:
    """Return (profile_compat, patterns_compat) for legacy HTMLBuilder consumers."""
    ov = profile["overview"]
    col_profiles = profile["columns"]

    profile_compat: dict = {
        "shape": (ov["row_count"], ov["col_count"]),
        "duplicates": ov["duplicate_rows"],
        "memory_usage_mb": ov["memory_mb"],
        "numeric_columns": [
            c for c, v in col_profiles.items() if v["inferred_role"] == "numeric"
        ],
        "categorical_columns": [
            c for c, v in col_profiles.items() if v["inferred_role"] == "categorical"
        ],
        "missing": {c: v["null_count"] for c, v in col_profiles.items()},
        "missing_pct": {c: v["null_pct"] for c, v in col_profiles.items()},
    }

    patterns_compat: dict = {
        "outliers": {col: d["count"] for col, d in patterns["outliers"].items()},
        "skewness": {
            d["column"]: d["skewness"]
            for d in patterns["skewed_columns"]
            if abs(d["skewness"]) > 1.0
        },
        "high_correlation_pairs": [
            (d["col_a"], d["col_b"], d["correlation"])
            for d in patterns["high_correlations"]
            if abs(d["correlation"]) >= 0.9
        ],
        "constant_columns": [
            col for col in df.columns if df[col].nunique(dropna=False) <= 1
        ],
        "nearly_constant_columns": [
            col for col in df.columns
            if len(df) > 0
            and df[col].nunique(dropna=False) > 1
            and df[col].value_counts(normalize=True, dropna=False).iloc[0] >= 0.95
        ],
        "high_cardinality": [
            col for col in df.select_dtypes(exclude=["number"]).columns
            if len(df) > 0 and df[col].nunique() / len(df) > 0.5
        ],
    }

    return profile_compat, patterns_compat


# ---------------------------------------------------------------------------
# `check` command
# ---------------------------------------------------------------------------

def cmd_check(args: argparse.Namespace) -> None:  # noqa: ARG001
    """Check whether Ollama is running and list available models."""
    console.print()
    console.print(Panel("[bold]Ollama Status Check[/bold]", expand=False))

    setup = check_ollama_setup()

    status_color = "green" if setup["running"] else "red"
    status_text = "running" if setup["running"] else "not running"
    console.print(f"\n  Ollama server: [{status_color}]{status_text}[/{status_color}]")

    if setup["running"]:
        models = setup["models"]
        if models:
            console.print(f"  Available models ({len(models)}):")
            for m in models:
                tag = "[green]★[/green] " if m.split(":")[0] == setup.get("recommended_model") else "  "
                console.print(f"    {tag}{m}")
        else:
            console.print("  [yellow]No models pulled yet.[/yellow]")
        if setup["recommended_model"]:
            console.print(
                f"\n  [green]Recommended model:[/green] {setup['recommended_model']}"
            )
    else:
        console.print(Panel(_OLLAMA_WARN, title="Setup Instructions", border_style="yellow"))

    console.print()


# ---------------------------------------------------------------------------
# `models` command
# ---------------------------------------------------------------------------

def cmd_models(args: argparse.Namespace) -> None:  # noqa: ARG001
    """List all downloaded Ollama models."""
    console.print()
    client = OllamaClient()
    models = client.list_models()

    if not models:
        console.print(
            Panel(
                "[yellow]No models found or Ollama is not running.[/yellow]\n"
                "Run [bold]ollama pull llama3[/bold] to download a model.",
                expand=False,
            )
        )
        return

    tbl = Table(title="Downloaded Ollama Models", box=box.ROUNDED, title_style="bold cyan")
    tbl.add_column("#", style="dim", width=4)
    tbl.add_column("Model Name", style="bold")
    for i, m in enumerate(models, 1):
        tbl.add_row(str(i), m)
    console.print(tbl)
    console.print()


# ---------------------------------------------------------------------------
# `analyze` command
# ---------------------------------------------------------------------------

def cmd_analyze(args: argparse.Namespace) -> None:
    """Run the full EDA pipeline on the supplied data file."""
    data_path: str = args.path
    output_dir: str = args.output_dir
    use_llm: bool = not args.no_llm
    model_name: str | None = args.model

    console.print()
    console.print(
        Panel(
            "[bold cyan]Auto EDA Storyteller[/bold cyan]\n"
            "[dim]AI-powered exploratory data analysis[/dim]",
            expand=False,
        )
    )
    console.print()

    dataset_name = Path(data_path).stem

    with _make_progress() as progress:

        # ------------------------------------------------------------------
        # [1/7] Load
        # ------------------------------------------------------------------
        task = progress.add_task(_STEP_FMT.format(step="[1/7]", label="Loading dataset…"), total=1)
        try:
            loader = DataLoader()
            df, validation = loader.load(data_path), loader.validate(loader.load(data_path))
            df = loader.load(data_path)
        except (FileNotFoundError, ValueError) as exc:
            progress.stop()
            console.print(f"\n[bold red] Error loading data:[/bold red] {exc}")
            sys.exit(1)
        progress.update(task, advance=1)

        if len(df) > config.MAX_ROWS_DISPLAY:
            console.print(
                f"  [yellow]⚠[/yellow]  Dataset has {len(df):,} rows — "
                f"capping at {config.MAX_ROWS_DISPLAY:,} for analysis."
            )
            df = df.head(config.MAX_ROWS_DISPLAY)

        # ------------------------------------------------------------------
        # [2/7] Profile
        # ------------------------------------------------------------------
        task = progress.add_task(_STEP_FMT.format(step="[2/7]", label="Profiling columns…"), total=1)
        profile = DataProfiler(df).profile()
        progress.update(task, advance=1)

        # ------------------------------------------------------------------
        # [3/7] Schema
        # ------------------------------------------------------------------
        task = progress.add_task(_STEP_FMT.format(step="[3/7]", label="Inferring schema…"), total=1)
        schema = SchemaInferrer(df, profile).infer()
        progress.update(task, advance=1)

        # ------------------------------------------------------------------
        # [4/7] Patterns
        # ------------------------------------------------------------------
        task = progress.add_task(_STEP_FMT.format(step="[4/7]", label="Detecting patterns…"), total=1)
        patterns = PatternDetector(df, profile).detect()
        progress.update(task, advance=1)

        # ------------------------------------------------------------------
        # [5/7] Visualisations
        # ------------------------------------------------------------------
        task = progress.add_task(
            _STEP_FMT.format(step="[5/7]", label="Generating visualizations…"), total=4
        )
        viz = Visualizer(df, output_dir=output_dir)
        plot_paths: dict[str, list[str]] = {
            "Distributions": [],
            "Correlations": [],
            "Categorical": [],
            "Outliers": [],
        }

        try:
            plot_paths["Distributions"] = [p for p in viz.plot_distributions() if p]
        except Exception as exc:  # noqa: BLE001
            console.print(f"  [dim yellow]Distribution plots failed: {exc}[/dim yellow]")
        progress.update(task, advance=1)

        try:
            corr = viz.plot_correlation_heatmap()
            if corr:
                plot_paths["Correlations"].append(corr)
            missing = viz.plot_missing_heatmap()
            if missing:
                plot_paths["Correlations"].append(missing)
        except Exception as exc:  # noqa: BLE001
            console.print(f"  [dim yellow]Correlation/missing plots failed: {exc}[/dim yellow]")
        progress.update(task, advance=1)

        try:
            plot_paths["Categorical"] = [p for p in viz.plot_categorical_counts() if p]
        except Exception as exc:  # noqa: BLE001
            console.print(f"  [dim yellow]Categorical plots failed: {exc}[/dim yellow]")
        progress.update(task, advance=1)

        total_plots = sum(len(v) for v in plot_paths.values())
        progress.update(task, advance=1)

        # ------------------------------------------------------------------
        # [6/7] LLM story
        # ------------------------------------------------------------------
        story = ""
        executive_summary = ""
        llm_model_used = "—"

        if use_llm:
            client = OllamaClient(
                model=model_name or config.DEFAULT_MODEL,
            )
            task = progress.add_task(
                _STEP_FMT.format(
                    step="[6/7]",
                    label=f"Generating story with Ollama [{client.model}]…",
                ),
                total=2,
            )

            if not client.health_check():
                progress.stop()
                console.print(
                    Panel(_OLLAMA_WARN, title="[yellow]Ollama Unavailable[/yellow]",
                          border_style="yellow")
                )
                progress.start()
                progress.update(task, advance=2)
            else:
                pb = PromptBuilder(profile, schema, patterns)
                try:
                    sys_p, usr_p = pb.build_story_prompt()
                    story, llm_model_used = client.generate_with_fallback(usr_p, system=sys_p)
                except Exception as exc:  # noqa: BLE001
                    console.print(f"  [yellow]⚠[/yellow]  Story generation failed: {exc}")
                    story = ""
                progress.update(task, advance=1)

                try:
                    sys_e, usr_e = pb.build_executive_summary_prompt()
                    executive_summary, _ = client.generate_with_fallback(usr_e, system=sys_e)
                except Exception as exc:  # noqa: BLE001
                    console.print(f"  [yellow]⚠[/yellow]  Executive summary failed: {exc}")
                    executive_summary = ""
                progress.update(task, advance=1)
        else:
            task = progress.add_task(
                _STEP_FMT.format(step="[6/7]", label="Skipping LLM (--no-llm)"), total=1
            )
            progress.update(task, advance=1)

        # ------------------------------------------------------------------
        # [7/7] Build & export report
        # ------------------------------------------------------------------
        task = progress.add_task(
            _STEP_FMT.format(step="[7/7]", label="Building report…"), total=1
        )
        report_builder = HTMLReportBuilder(
            profile=profile,
            schema=schema,
            patterns=patterns,
            story=story,
            executive_summary=executive_summary,
            plot_paths=plot_paths,
            output_dir=output_dir,
        )
        html_content = report_builder.build()

        exporter = Exporter(
            html_content=html_content,
            profile=profile,
            story=story,
            patterns=patterns,
            output_dir=output_dir,
            dataset_name=dataset_name,
        )
        all_paths = exporter.export_all()
        progress.update(task, advance=1)

    # ----------------------------------------------------------------------
    # Post-pipeline rich output
    # ----------------------------------------------------------------------
    html_path = all_paths["html"]
    md_path = all_paths["markdown"]
    pdf_path = all_paths.get("pdf")

    ov = profile["overview"]
    from eda.pattern_detector import PatternDetector as _PD  # already imported, alias for clarity
    quality_score = report_builder._compute_quality_score()

    # Summary table
    summary_tbl = Table(
        title="Analysis Summary",
        box=box.ROUNDED,
        title_style="bold",
        show_header=True,
        header_style="bold white on #16213e",
    )
    summary_tbl.add_column("Metric", style="dim", min_width=22)
    summary_tbl.add_column("Value", style="bold")
    summary_tbl.add_row("Dataset", dataset_name)
    summary_tbl.add_row("Rows", f"{ov['row_count']:,}")
    summary_tbl.add_row("Columns", str(ov["col_count"]))
    summary_tbl.add_row("Missing data", f"{ov['null_percentage']:.1f}%")
    summary_tbl.add_row("Duplicate rows", str(ov["duplicate_rows"]))
    q_color = "green" if quality_score >= 7 else "yellow" if quality_score >= 4 else "red"
    summary_tbl.add_row("Data quality score", f"[{q_color}]{quality_score}/10[/{q_color}]")
    summary_tbl.add_row("Plots generated", str(total_plots))
    summary_tbl.add_row("LLM model used", llm_model_used)
    console.print(summary_tbl)
    console.print()

    # Executive summary block
    if executive_summary:
        console.print(
            Panel(
                f"[italic]{executive_summary}[/italic]",
                title="[bold]Executive Summary[/bold]",
                border_style="blue",
                padding=(1, 2),
            )
        )
        console.print()

    # Top 3 findings
    findings = patterns.get("interesting_findings", [])[:3]
    if findings:
        console.print("[bold]Top Findings[/bold]")
        for f in findings:
            console.print(f"  [cyan]◆[/cyan] {f}")
        console.print()

    # Completion panel with paths
    path_lines = [f"[green]HTML:[/green]     {html_path}"]
    if md_path:
        path_lines.append(f"[blue]Markdown:[/blue] {md_path}")
    if pdf_path:
        path_lines.append(f"[red]PDF:[/red]      {pdf_path}")
    console.print(
        Panel(
            "[bold green]Analysis Complete![/bold green]\n\n"
            + "\n".join(path_lines),
            expand=False,
            border_style="green",
        )
    )
    console.print(f"\n[bold]Open your report:[/bold] [underline]{html_path}[/underline]\n")


# ---------------------------------------------------------------------------
# Argument parser + entrypoint
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app.py",
        description="Auto EDA Storyteller — AI-powered exploratory data analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", title="commands")
    sub.required = True

    # ---- analyze ----
    analyze = sub.add_parser(
        "analyze",
        help="Run full EDA pipeline on a data file",
        description="Run the full EDA + storytelling pipeline on a CSV/Excel/JSON file.",
    )
    analyze.add_argument("path", help="Path to the data file (CSV, TSV, XLSX, JSON)")
    analyze.add_argument(
        "--model", default=None, metavar="MODEL",
        help="Ollama model to use (default: from config / .env)",
    )
    analyze.add_argument(
        "--no-llm", action="store_true",
        help="Skip LLM story generation; still produce stats + plots",
    )
    analyze.add_argument(
        "--output-dir", default=config.OUTPUT_DIR, metavar="DIR",
        help=f"Directory for output files (default: {config.OUTPUT_DIR})",
    )
    analyze.set_defaults(func=cmd_analyze)

    # ---- check ----
    chk = sub.add_parser("check", help="Check if Ollama is running and list models")
    chk.set_defaults(func=cmd_check)

    # ---- models ----
    mdl = sub.add_parser("models", help="List all downloaded Ollama models")
    mdl.set_defaults(func=cmd_models)

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
