"""Command line interface for the stairstep: generate, evaluate, export, validate-twb, ..."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from .domain import BOOTSTRAP_BLOCK, BOOTSTRAP_RESAMPLES, DEFAULT_SEED, FROZEN_LAG
from .evaluate import evaluate as run_evaluate
from .exporter import DEFAULT_EXPORT_LAGS, export_all
from .integrity import IntegrityError
from .lags import compare_lags
from .overrides import build_override_log, summarise
from .render import (
    lag_table,
    override_table,
    reversal_lines,
    segment_table,
    stairstep_table,
)
from .report import build_report
from .store import SnapshotStore
from .synth import SynthConfig
from .synth import generate as run_generate
from .twb_validate import validate_twb

app = typer.Typer(
    help="Forecast value added for each S&OP step, scored at the frozen-horizon lag.",
    no_args_is_help=True,
    add_completion=False,
)

DEFAULT_DB = Path("data/fvastairstep.duckdb")
DbOption = Annotated[Path, typer.Option("--db", help="DuckDB snapshot store.")]
SeedOption = Annotated[int, typer.Option(help="Bootstrap seed.")]
BlockOption = Annotated[int, typer.Option("--block-length", help="Bootstrap block length, weeks.")]
ResampleOption = Annotated[int, typer.Option(help="Bootstrap resamples.")]


def _open(db: Path) -> SnapshotStore:
    if not db.is_file():
        typer.echo(f"error: {db} does not exist; run `fvastairstep generate` first", err=True)
        raise typer.Exit(2)
    return SnapshotStore(db, read_only=True)


def _fail(exc: Exception) -> typer.Exit:
    typer.echo(f"error: {exc}", err=True)
    return typer.Exit(1)


@app.command()
def generate(
    seed: Annotated[int, typer.Option(help="Generator seed.")] = DEFAULT_SEED,
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("data"),
) -> None:
    """Write the synthetic snapshot store (DuckDB) and truth.json."""
    out.mkdir(parents=True, exist_ok=True)
    db = out / DEFAULT_DB.name
    if db.exists():
        db.unlink()
    data = run_generate(SynthConfig(seed=seed))
    with SnapshotStore.from_synthetic(data, db) as store:
        n_versions = store.con.execute("SELECT count(*) FROM snapshots").fetchone()[0]
    (out / "truth.json").write_text(json.dumps(data.truth, indent=2) + "\n")
    typer.echo(
        f"wrote {db}: {data.n_series} series, {data.actuals.shape[1]} weeks of actuals, "
        f"{n_versions:,} versions at lags {sorted(data.forecasts)}"
    )


@app.command()
def evaluate(
    lag: Annotated[int, typer.Option(help="Lag at which each step is scored.")] = FROZEN_LAG,
    db: DbOption = DEFAULT_DB,
    seed: SeedOption = DEFAULT_SEED,
    block_length: BlockOption = BOOTSTRAP_BLOCK,
    resamples: ResampleOption = BOOTSTRAP_RESAMPLES,
) -> None:
    """Integrity-check the store, then score every step at one lag."""
    with _open(db) as store:
        try:
            ev = run_evaluate(store, lag, seed=seed, block_length=block_length, resamples=resamples)
        except (IntegrityError, ValueError) as exc:
            raise _fail(exc) from exc
    typer.echo(f"Lag {lag}: {ev.n_cells:,} cells, {ev.n_weeks} weeks. FVA in WMAPE points.\n")
    typer.echo(stairstep_table(ev))
    typer.echo("\nBy family x customer:\n")
    typer.echo(segment_table(ev))


@app.command()
def stairstep(
    lag: Annotated[int, typer.Option(help="Lag at which each step is scored.")] = FROZEN_LAG,
    compare_lags_opt: Annotated[
        tuple[int, int] | None,
        typer.Option("--compare-lags", help="Two lags to compare, e.g. --compare-lags 0 2."),
    ] = None,
    db: DbOption = DEFAULT_DB,
    seed: SeedOption = DEFAULT_SEED,
    block_length: BlockOption = BOOTSTRAP_BLOCK,
    resamples: ResampleOption = BOOTSTRAP_RESAMPLES,
) -> None:
    """The stairstep at one lag, or two lags side by side with ranking reversals flagged."""
    kw = {"seed": seed, "block_length": block_length, "resamples": resamples}
    with _open(db) as store:
        try:
            if compare_lags_opt is None:
                ev = run_evaluate(store, lag, **kw)
                typer.echo(stairstep_table(ev))
                return
            cmp = compare_lags(store, compare_lags_opt, **kw)
        except (IntegrityError, ValueError) as exc:
            raise _fail(exc) from exc
    typer.echo(lag_table(cmp))
    typer.echo("")
    for line in reversal_lines(cmp):
        typer.echo(line)


@app.command()
def overrides(
    lag: Annotated[int, typer.Option(help="Lag at which overrides are scored.")] = FROZEN_LAG,
    db: DbOption = DEFAULT_DB,
    seed: SeedOption = DEFAULT_SEED,
    block_length: BlockOption = BOOTSTRAP_BLOCK,
    resamples: ResampleOption = BOOTSTRAP_RESAMPLES,
) -> None:
    """Hit rate and FVA of sales overrides by direction and size."""
    with _open(db) as store:
        try:
            ev = run_evaluate(store, lag, seed=seed, block_length=block_length, resamples=resamples)
            log = build_override_log(store.eval_frame(lag))
        except (IntegrityError, ValueError) as exc:
            raise _fail(exc) from exc
    typer.echo(f"Lag {lag}: {len(log):,} sales overrides of {ev.n_cells:,} cells.\n")
    typer.echo(override_table(summarise(log, ev)))


@app.command()
def export(
    out: Annotated[Path, typer.Option(help="Directory for the CSV extracts.")] = Path(
        "tableau/data"
    ),
    lags: Annotated[str, typer.Option(help="Comma-separated lags to export.")] = ",".join(
        map(str, DEFAULT_EXPORT_LAGS)
    ),
    db: DbOption = DEFAULT_DB,
    seed: SeedOption = DEFAULT_SEED,
    block_length: BlockOption = BOOTSTRAP_BLOCK,
    resamples: ResampleOption = BOOTSTRAP_RESAMPLES,
) -> None:
    """Write forecast_eval.csv, stairstep_summary.csv and override_log.csv."""
    try:
        lag_list = sorted({int(x) for x in lags.split(",") if x.strip()})
    except ValueError as exc:
        raise _fail(ValueError(f"--lags must be comma-separated integers, got {lags!r}")) from exc
    with _open(db) as store:
        try:
            counts = export_all(
                store, out, lag_list, seed=seed, block_length=block_length, resamples=resamples
            )
        except (IntegrityError, ValueError) as exc:
            raise _fail(exc) from exc
    for name, n in counts.items():
        typer.echo(f"wrote {out / (name + '.csv')}: {n:,} rows")


@app.command("validate-twb")
def validate_twb_command(
    path: Annotated[Path, typer.Argument(help="Workbook to validate.")] = Path(
        "tableau/fvastairstep.twb"
    ),
    data_dir: Annotated[Path, typer.Option(help="Directory holding the CSV extracts.")] = Path(
        "tableau/data"
    ),
) -> None:
    """Check fields, captions and paths in the Tableau workbook without opening Tableau."""
    problems = validate_twb(path, data_dir)
    if problems:
        for problem in problems:
            typer.echo(f"error: {problem}", err=True)
        raise typer.Exit(1)
    typer.echo(f"{path}: valid")


@app.command()
def report(
    out: Annotated[Path | None, typer.Option(help="Write Markdown here instead of stdout.")] = None,
    db: DbOption = DEFAULT_DB,
    seed: SeedOption = DEFAULT_SEED,
    block_length: BlockOption = BOOTSTRAP_BLOCK,
    resamples: ResampleOption = BOOTSTRAP_RESAMPLES,
) -> None:
    """Stairstep, lag sensitivity, overrides and segments in one report."""
    with _open(db) as store:
        try:
            text = build_report(store, seed=seed, block_length=block_length, resamples=resamples)
        except (IntegrityError, ValueError) as exc:
            raise _fail(exc) from exc
    if out is None:
        typer.echo(text)
    else:
        out.write_text(text)
        typer.echo(f"wrote {out}")
