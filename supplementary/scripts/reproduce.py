"""Rebuild supplement data and Fig. S1 from frozen repository archives."""

import argparse
import csv
import math
import os
import statistics
import tempfile
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path


SUPPLEMENT = Path(__file__).resolve().parents[1]
ROOT = SUPPLEMENT.parent
SEEDS = tuple(map(str, range(42, 47)))
ARMS = ("N", "NG", "SG", "SR", "SA")
SCENARIOS = {
    "correct_clean": "Timely · clean",
    "correct_drift1": "Timely · weak drift",
    "correct_bias4": "Timely · strong bias",
    "delay12_clean": "12-step delay · clean",
    "delay12_drift1": "12-step delay · weak drift",
    "delay12_bias4": "12-step delay · strong bias",
}
ARCHIVES = {
    "E1b": "logistics_e1b/logistics_e1b_20260918_v1",
    "E1e": "logistics_e1e/logistics_e1e_20260920_v1",
    "E1f": "logistics_e1f/logistics_e1f_20260921_v1",
    "E1g": "logistics_e1g/logistics_e1g_20260922_v1",
    "release": "scoring_release/scoring_v01_20260927_final",
    "RQ3": "rq3_prediction/rq3_selective_confirmation_20261030_v1",
}


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write(path: Path, header: tuple[str, ...], rows: list[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _select(rows: list[dict[str, str]], **criteria: str) -> list[dict[str, str]]:
    return [row for row in rows if all(row[key] == value for key, value in criteria.items())]


def _quantize(value: Decimal, places: int) -> Decimal:
    return value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _decimal3(value: Decimal) -> str:
    return str(_quantize(value, 3))


def _close(value: Decimal, reference: Decimal, label: str) -> None:
    if not math.isclose(value, reference, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{label}: {value} differs from archived value {reference}")


def _metric(
    by_seed: list[dict[str, str]], summary: list[dict[str, str]], metric: str,
    **criteria: str,
) -> tuple[list[dict[str, str]], Decimal, Decimal]:
    rows = sorted(_select(by_seed, **criteria), key=lambda row: row["seed"])
    summary_rows = _select(summary, **criteria)
    if tuple(row["seed"] for row in rows) != SEEDS or len(summary_rows) != 1:
        raise ValueError(f"Unexpected archived rows for {criteria}")
    values = [Decimal(row[metric]) for row in rows]
    mean, sd = statistics.mean(values), statistics.stdev(values)
    archived = summary_rows[0]
    if int(archived[f"{metric}_count"]) != len(SEEDS):
        raise ValueError(f"Missing seed-level values for {criteria}, {metric}")
    _close(mean, Decimal(archived[f"{metric}_mean"]), f"{criteria}, {metric} mean")
    _close(sd, Decimal(archived[f"{metric}_std"]), f"{criteria}, {metric} SD")
    return rows, mean, sd


def _tables() -> tuple[list[list[list[str]]], list[tuple], list[tuple]]:
    source = {}
    for archive, relative_path in ARCHIVES.items():
        if archive != "RQ3":
            folder = ROOT / "results" / relative_path
            source[archive] = (_read(folder / "metrics_by_seed.csv"), _read(folder / "summary.csv"))
    samples, rounding = [], []

    def cell(
        table: str, label: str, variant: str, archive: str, metric: str,
        *, percent: bool = False, include_sd: bool = False, **criteria: str,
    ) -> str:
        rows, mean, sd = _metric(*source[archive], metric, **criteria)
        samples.extend(
            (table, label, variant, archive, metric, row["seed"], row[metric]) for row in rows
        )
        scale = 100 if percent else 1
        # Retain the precision used in the archived paper tables and cited in the manuscript.
        historical_places = 3 if table == "S1" else (2 if percent else 4)
        displayed = []
        stats = [("mean", mean)] + ([("sample SD", sd)] if include_sd else [])
        for statistic, value in stats:
            value *= scale
            direct = _decimal3(value)
            display = _decimal3(_quantize(value, historical_places))
            if direct != display:
                rounding.append((table, label, variant, metric, statistic, str(value), direct, display))
            displayed.append(display)
        return " ± ".join(displayed)

    s1 = []
    for method, name in [
        ("pooled_marginal", "Pooled reference, marginal residual"),
        ("regime_marginal", "Regime-conditioned reference, marginal residual"),
        ("regime_conditional", "Regime-conditioned reference, conditional residual"),
    ]:
        metrics = [
            cell("S1", name, method, "E1b", field, percent=percent,
                 method=method, scenario="observed", regime="all")
            for field, percent in [
                ("precision", True), ("recall", True), ("f1", False),
                ("average_precision", False), ("bystander_fpr", True),
            ]
        ]
        s1.append([name, *metrics])

    observed = {"regime": "all", "view": "observed", "window": "all"}
    s2a = []
    for residual, condition, scenario, field, name in [
        ("Marginal", "1× bias, two 12-step events", "steady_d12_n2_m1", "recall", "Recall (%)"),
        ("Marginal", "1× bias, two 12-step events", "steady_d12_n2_m1", "f1", "F1"),
        ("Conditional", "1× bias, two 12-step events", "steady_d12_n2_m1", "recall", "Recall (%)"),
        ("Conditional", "1× bias, two 12-step events", "steady_d12_n2_m1", "f1", "F1"),
        ("Marginal", "4-step events", "duration4", "f1", "F1"),
        ("Marginal", "4× bias", "magnitude4", "f1", "F1"),
    ]:
        label = f"{residual}, {condition}"
        reference = f"regime_{residual.lower()}"
        values = [
            cell("S2A", label, temporal, "release", field, percent=(field == "recall"),
                 method=reference, scenario=scenario, temporal=temporal, **observed)
            for temporal in ("point", "ewma")
        ]
        s2a.append([residual, condition, name, values[0], "—", values[1]])
    for field, name in [("f1", "F1"), ("post_event_fpr", "Post-event FPR (%)")]:
        values = [
            cell("S2A", "Conditional, 2× bias", temporal, "E1e", field,
                 percent=(field == "post_event_fpr"), method="regime_conditional",
                 scenario="steady_m2_r10_k1", temporal=temporal, support="common", **observed)
            for temporal in ("sma", "ewma")
        ]
        s2a.append(["Conditional", "2× bias", name, "—", *values])

    s2b = []
    for condition, scenario, view, window, field, label in [
        ("12-step event starting 6 steps before transition", "switch_before6", "observed",
         "all", "recall", "Recall"),
        ("12-step event starting 6 steps before transition", "switch_before6", "observed",
         "all", "post_event_fpr", "Post-event FPR"),
        ("Clean copy, 12-step record delay", "switch_delay12", "clean",
         "record_transition", "clean_channel_fpr", "FPR in 12 steps after record update"),
    ]:
        values = [
            cell("S2B", condition, temporal, "E1g", field, percent=True,
                 method="regime_conditional", scenario=scenario, temporal=temporal,
                 view=view, window=window, regime="all")
            for temporal in ("ewma", "carry")
        ]
        s2b.append([condition, label, *values])

    s3 = []
    for duration, scenario in [("12", "steady_d12_n2_m1"), ("24", "duration24")]:
        for temporal, label in [("point", "Pointwise"), ("ewma", "EWMA"), ("cusum", "CUSUM")]:
            metrics = [
                cell("S3", f"{duration}-step event", temporal, "E1f", field,
                     percent=(field != "f1"), include_sd=(field == "f1"),
                     method="regime_conditional", scenario=scenario, temporal=temporal, **observed)
                for field in ("f1", "recall", "post_event_fpr")
            ]
            s3.append([duration, label, *metrics])
    return [s1, s2a, s2b, s3], samples, rounding


def _check_markdown(tables: list[list[list[str]]]) -> None:
    lines = (SUPPLEMENT / "Supplementary_Material.md").read_text(encoding="utf-8").splitlines()
    table_groups = []
    for index, line in enumerate(lines):
        if line.startswith("|"):
            if index == 0 or not lines[index - 1].startswith("|"):
                table_groups.append([])
            table_groups[-1].append([value.strip() for value in line.strip("|").split("|")])
    displayed = [group[2:] for group in table_groups]
    if displayed != tables:
        for number, expected in enumerate(tables):
            actual = displayed[number] if number < len(displayed) else []
            if actual != expected:
                raise ValueError(f"Markdown table {number + 1} differs from archive: {expected}")
        raise ValueError("Unexpected additional table in the supplement")


def _rq3() -> tuple[list[tuple], list[tuple], list[list[Decimal]]]:
    folder = ROOT / "results" / ARCHIVES["RQ3"]
    rows = _read(folder / "metrics_by_repeat.csv")
    paired = _read(folder / "paired_summary.csv")
    run_rows, summary_rows, matrix = [], [], []

    def mean(view: str, arm: str, stratum: str = "all") -> Decimal:
        entries = _select(rows, target="arrival_proxy", view=view, arm=arm, stratum=stratum)
        by_seed = defaultdict(dict)
        for row in sorted(entries, key=lambda entry: (entry["seed"], entry["repeat"])):
            seed, repeat = row["seed"], row["repeat"]
            if repeat in by_seed[seed] or (stratum == "all" and row["n_batches"] != "500"):
                raise ValueError(f"Invalid evaluation row for {view}, {arm}, {stratum}")
            by_seed[seed][repeat] = Decimal(row["mae"])
            run_rows.append((view, stratum, arm, seed, repeat, row["n_batches"], row["mae"]))
        if set(by_seed) != set(SEEDS) or any(set(runs) != {"0", "1"} for runs in by_seed.values()):
            raise ValueError(f"Incomplete paired optimization runs for {view}, {arm}, {stratum}")
        return statistics.mean(statistics.mean(runs.values()) for runs in by_seed.values())

    for view, label in SCENARIOS.items():
        values = [mean(view, arm) for arm in ARMS]
        matrix.append(values)
        summary_rows.extend((view, label, arm, str(value)) for arm, value in zip(ARMS, values))

    for column, arm in enumerate(ARMS):
        _close(statistics.mean(row[column] for row in matrix), mean("suite", arm), f"{arm} suite MAE")

    def check_difference(view: str, stratum: str, value: Decimal, expected: str) -> None:
        matches = _select(paired, target="arrival_proxy", view=view, stratum=stratum, comparison="SG-N")
        if len(matches) != 1:
            raise ValueError(f"Missing paired summary for {view}/{stratum}")
        _close(value, Decimal(matches[0]["mean"]), f"{view}/{stratum} SG−N")
        if _decimal3(value) != expected:
            raise ValueError(f"Manuscript value {expected} differs from {view}/{stratum}: {value}")

    check_difference("correct_bias4", "all", matrix[2][2] - matrix[2][0], "-0.050")
    check_difference("delay12_bias4", "all", matrix[5][2] - matrix[5][0], "-0.063")
    for channel, expected in zip(("channel_0", "channel_1", "channel_2"), ("-0.136", "-0.012", "0.000")):
        difference = mean("correct_bias4", "SG", channel) - mean("correct_bias4", "N", channel)
        check_difference("correct_bias4", channel, difference, expected)
    return run_rows, summary_rows, matrix


def _plot(path: Path, matrix: list[list[Decimal]]) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "potrochemical-supplement-mpl"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7, 3.22), facecolor="white")
    ax = fig.add_axes([0.32, 0.07, 0.54, 0.81])
    cmap = plt.get_cmap("Blues_r")
    values = [[float(value) for value in row] for row in matrix]
    image = ax.imshow(values, cmap=cmap, vmin=1.57, vmax=1.72,
                      aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(ARMS)), ARMS, fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(SCENARIOS)), list(SCENARIOS.values()), fontsize=9)
    ax.tick_params(length=0, pad=7)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            red, green, blue, _ = cmap(image.norm(float(value)))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            ax.text(j, i, _decimal3(value), ha="center", va="center", fontsize=9,
                    color="white" if luminance < 0.55 else "#162c40")
    ax.set_xticks([i - 0.5 for i in range(1, len(ARMS))], minor=True)
    ax.set_yticks([i - 0.5 for i in range(1, len(SCENARIOS))], minor=True)
    ax.grid(which="minor", color="#d9e3ec", linewidth=0.55)
    ax.tick_params(which="minor", length=0)
    ax.axhline(2.5, color="#536c80", linewidth=1)
    for spine in ax.spines.values():
        spine.set_color("#536c80")
        spine.set_linewidth(0.6)
    cax = fig.add_axes([0.885, 0.07, 0.018, 0.81])
    colorbar = fig.colorbar(image, cax=cax, ticks=[1.57, 1.60, 1.63, 1.66, 1.69, 1.72], format="%.3f")
    colorbar.ax.tick_params(labelsize=7.5, length=2, pad=3)
    colorbar.outline.set_linewidth(0.5)
    colorbar.set_label("MAE", fontsize=8)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    """Verify the edited Markdown tables and regenerate the data and heatmap."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=SUPPLEMENT)
    out = parser.parse_args().output_dir
    data = out / "data"
    tables, samples, rounding = _tables()
    _check_markdown(tables)
    runs, values, matrix = _rq3()
    data.mkdir(parents=True, exist_ok=True)
    _write(data / "table_seed_metrics.csv",
           ("table", "condition", "variant", "archive", "archive_field", "seed", "value"), samples)
    _write(data / "rounding_audit.csv",
           ("table", "condition", "variant", "archive_field", "statistic", "recomputed", "direct_3dp", "displayed"), rounding)
    _write(data / "figure_s1_by_run.csv",
           ("view", "stratum", "arm", "seed", "repeat", "n_batches", "mae"), runs)
    _write(data / "figure_s1_mae.csv", ("view", "scenario", "arm", "mae"), values)
    _plot(out / "Fig_S1.png", matrix)
    print(f"Verified four table blocks, {len(samples)} table input values, "
          f"{len(runs)} prediction input rows, and {len(values)} heatmap cells.")


if __name__ == "__main__":
    main()
