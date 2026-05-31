from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3

from .config import load_settings
from .database import Database

METRICS = {
    "memory_used_mib": ("Memory Used", "MiB", "memory_used_mib", 1.0),
    "gpu_util_percent": ("GPU Utilization", "%", "gpu_util_percent", 1.0),
    "memory_util_percent": ("Memory Utilization", "%", "memory_util_percent", 1.0),
    "temperature_c": ("Temperature", "C", "temperature_c", 1.0),
    "power_draw_w": ("Power Draw", "W", "power_draw_mw", 0.001),
    "fan_speed_percent": ("Fan Speed", "%", "fan_speed_percent", 1.0),
}


def _parse_time(value: str | None, default: datetime) -> datetime:
    if value is None:
        return default
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed.astimezone(timezone.utc)


def _series(rows: list[sqlite3.Row], metric: str) -> dict[str, tuple[list[datetime], list[float]]]:
    _, _, source, scale = METRICS[metric]
    grouped: dict[str, tuple[list[datetime], list[float]]] = defaultdict(lambda: ([], []))
    for row in rows:
        value = row[source]
        if value is None:
            continue
        label = f'GPU {row["gpu_index"]}: {row["name"]} ({row["gpu_uuid"]})'
        timestamps, values = grouped[label]
        timestamps.append(datetime.fromisoformat(row["sampled_at"]))
        values.append(float(value) * scale)
    return grouped


def _filter_rows(rows: list[sqlite3.Row], selectors: list[str] | None) -> list[sqlite3.Row]:
    if not selectors:
        return rows
    selected_rows = []
    for row in rows:
        if row["gpu_uuid"] in selectors or str(row["gpu_index"]) in selectors:
            selected_rows.append(row)
    return selected_rows


def render_chart(
    rows: list[sqlite3.Row],
    metrics: list[str],
    start: datetime,
    end: datetime,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(
        nrows=len(metrics),
        ncols=1,
        figsize=(13, max(3.0, 2.8 * len(metrics))),
        sharex=True,
        squeeze=False,
    )
    for axis, metric in zip(axes[:, 0], metrics, strict=True):
        title, unit, _, _ = METRICS[metric]
        for label, (timestamps, values) in _series(rows, metric).items():
            axis.plot(timestamps, values, label=label, linewidth=1.4)
        axis.set_title(title)
        axis.set_ylabel(unit)
        axis.set_xlim(start, end)
        axis.grid(alpha=0.3)
        if axis.lines:
            axis.legend(loc="upper left", fontsize="small")
        else:
            axis.text(
                0.5,
                0.5,
                "No samples in the selected time range.",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
    axes[-1, 0].set_xlabel("Time")
    figure.autofmt_xdate()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render recorded GPU metrics with matplotlib.")
    parser.add_argument("--config", help="TOML configuration file. Defaults are used when omitted.")
    parser.add_argument("--from", dest="start", help="Start time in ISO 8601 format. Defaults to 24 hours ago.")
    parser.add_argument("--to", dest="end", help="End time in ISO 8601 format. Defaults to now.")
    parser.add_argument(
        "--metric",
        action="append",
        choices=tuple(METRICS),
        help="Metric to draw. Repeat to select multiple metrics.",
    )
    parser.add_argument(
        "--gpu",
        action="append",
        help="GPU UUID or zero-based index to draw. Repeat to select multiple GPUs.",
    )
    parser.add_argument("--output", default="./var/gpu_metrics.png", help="Output chart path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    now = datetime.now(timezone.utc)
    end = _parse_time(args.end, now)
    start = _parse_time(args.start, end - timedelta(hours=24))
    if start >= end:
        raise ValueError("--from must be earlier than --to")
    settings = load_settings(args.config)
    database = Database(settings.storage.database)
    database.initialize()
    rows = _filter_rows(database.fetch_metrics(start.isoformat(), end.isoformat()), args.gpu)
    metrics = args.metric or ["memory_used_mib", "gpu_util_percent", "temperature_c", "power_draw_w"]
    output_path = Path(args.output).expanduser().resolve()
    render_chart(rows, metrics, start, end, output_path)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
