from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta, timezone, tzinfo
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


def _gpu_label(row: sqlite3.Row) -> str:
    return f'GPU {row["gpu_index"]}: {row["name"]}'


def _display_time(value: datetime, display_timezone: tzinfo | None = None) -> datetime:
    return value.astimezone(display_timezone)


def _timezone_label(display_timezone: tzinfo) -> str:
    offset = datetime.now(display_timezone).strftime("%z")
    return f"UTC{offset[:3]}:{offset[3:]}"


def _parse_time(value: str | None, default: datetime) -> datetime:
    if value is None:
        return default
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.astimezone()
    return parsed.astimezone(timezone.utc)


def _series(
    rows: list[sqlite3.Row],
    metric: str,
    display_timezone: tzinfo | None = None,
) -> dict[str, tuple[list[datetime], list[float]]]:
    _, _, source, scale = METRICS[metric]
    grouped: dict[str, tuple[list[datetime], list[float]]] = defaultdict(lambda: ([], []))
    for row in rows:
        value = row[source]
        if value is None:
            continue
        label = _gpu_label(row)
        timestamps, values = grouped[label]
        timestamps.append(_display_time(datetime.fromisoformat(row["sampled_at"]), display_timezone))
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
    from matplotlib import dates as mdates

    display_timezone = datetime.now().astimezone().tzinfo
    assert display_timezone is not None
    display_start = _display_time(start, display_timezone)
    display_end = _display_time(end, display_timezone)
    figure, axes = plt.subplots(
        nrows=len(metrics),
        ncols=1,
        figsize=(13, max(3.0, 2.8 * len(metrics))),
        sharex=True,
        squeeze=False,
    )
    for axis, metric in zip(axes[:, 0], metrics, strict=True):
        title, unit, _, _ = METRICS[metric]
        for label, (timestamps, values) in _series(rows, metric, display_timezone).items():
            axis.plot(timestamps, values, label=label, linewidth=1.4)
        axis.set_title(title)
        axis.set_ylabel(unit)
        axis.set_xlim(display_start, display_end)
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M", tz=display_timezone))
        axis.grid(alpha=0.3)
        if axis.lines:
            axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize="small")
        else:
            axis.text(
                0.5,
                0.5,
                "No samples in the selected time range.",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
    axes[-1, 0].set_xlabel(f"Time: {_timezone_label(display_timezone)}")
    figure.autofmt_xdate()
    figure.tight_layout(rect=(0, 0, 0.78, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def render_html(
    rows: list[sqlite3.Row],
    metrics: list[str],
    start: datetime,
    end: datetime,
    output_path: Path,
) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    display_timezone = datetime.now().astimezone().tzinfo
    assert display_timezone is not None
    display_start = _display_time(start, display_timezone)
    display_end = _display_time(end, display_timezone)
    figure = make_subplots(
        rows=len(metrics),
        cols=1,
        shared_xaxes=True,
        subplot_titles=[METRICS[metric][0] for metric in metrics],
        vertical_spacing=min(0.08, 0.25 / len(metrics)),
    )
    for metric_index, metric in enumerate(metrics):
        _, unit, source, scale = METRICS[metric]
        grouped: dict[str, tuple[list[datetime], list[float], list[list[str]]]] = defaultdict(
            lambda: ([], [], [])
        )
        for row in rows:
            value = row[source]
            if value is None:
                continue
            timestamps, values, custom_data = grouped[_gpu_label(row)]
            timestamps.append(_display_time(datetime.fromisoformat(row["sampled_at"]), display_timezone))
            values.append(float(value) * scale)
            custom_data.append([row["gpu_uuid"]])
        for label, (timestamps, values, custom_data) in grouped.items():
            figure.add_trace(
                go.Scatter(
                    x=timestamps,
                    y=values,
                    mode="lines",
                    name=label,
                    legendgroup=label,
                    showlegend=metric_index == 0,
                    customdata=custom_data,
                    hovertemplate=(
                        f"{label}<br>"
                        "UUID: %{customdata[0]}<br>"
                        "Time: %{x}<br>"
                        f"{METRICS[metric][0]}: %{{y}} {unit}"
                        "<extra></extra>"
                    ),
                ),
                row=metric_index + 1,
                col=1,
            )
        figure.update_yaxes(title_text=unit, row=metric_index + 1, col=1)

    figure.update_xaxes(range=[display_start, display_end])
    figure.update_layout(
        title="GPU Metrics",
        height=max(480, 260 * len(metrics)),
        hovermode="x unified",
        legend={
            "x": 1.01,
            "xanchor": "left",
            "y": 1,
            "yanchor": "top",
        },
        margin={"l": 70, "r": 320, "t": 80, "b": 70},
        annotations=[
            *figure.layout.annotations,
            {
                "text": "Time controls: Left/Right pan, Up zoom in, Down zoom out",
                "x": 0,
                "xref": "paper",
                "y": -0.08,
                "yref": "paper",
                "showarrow": False,
                "xanchor": "left",
            },
        ],
    )
    figure.update_xaxes(title_text=f"Time: {_timezone_label(display_timezone)}", row=len(metrics), col=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        figure.to_html(
            full_html=True,
            include_plotlyjs=True,
            post_script=_keyboard_controls_script(),
        ),
        encoding="utf-8",
    )


def _keyboard_controls_script() -> str:
    return """
const plot = document.getElementById('{plot_id}');
document.addEventListener('keydown', (event) => {
  if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key)) {
    return;
  }
  if (event.altKey || event.ctrlKey || event.metaKey ||
      ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName)) {
    return;
  }
  const range = plot.layout.xaxis.range;
  if (!range || range.length !== 2) {
    return;
  }
  const start = new Date(range[0]).getTime();
  const end = new Date(range[1]).getTime();
  const center = (start + end) / 2;
  const span = end - start;
  let nextStart = start;
  let nextEnd = end;
  if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
    const direction = event.key === 'ArrowLeft' ? -1 : 1;
    const shift = direction * span * 0.25;
    nextStart += shift;
    nextEnd += shift;
  } else {
    const factor = event.key === 'ArrowUp' ? 0.5 : 2;
    nextStart = center - span * factor / 2;
    nextEnd = center + span * factor / 2;
  }
  const update = {};
  Object.keys(plot.layout)
    .filter((key) => /^xaxis\\d*$/.test(key))
    .forEach((key) => {
      update[`${key}.range`] = [
        new Date(nextStart).toISOString(),
        new Date(nextEnd).toISOString(),
      ];
    });
  Plotly.relayout(plot, update);
  event.preventDefault();
});
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render recorded GPU metrics as interactive HTML or static PNG.")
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
    parser.add_argument(
        "--output",
        default="./var/gpu_metrics.html",
        help="Output chart path. Use .html for interactive HTML or .png for a static image.",
    )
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
    if output_path.suffix.lower() == ".html":
        render_html(rows, metrics, start, end, output_path)
    elif output_path.suffix.lower() == ".png":
        render_chart(rows, metrics, start, end, output_path)
    else:
        raise ValueError("--output must use a .html or .png suffix")
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
