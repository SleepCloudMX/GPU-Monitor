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
BACKGROUND = "#ffffff"
PANEL_BACKGROUND = "#f7f8fa"
GRID_COLOR = "#d8dde5"
TEXT_COLOR = "#1f2937"
MUTED_TEXT_COLOR = "#64748b"
ACCENT_COLOR = "#2563eb"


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
    figure.patch.set_facecolor(BACKGROUND)
    for axis, metric in zip(axes[:, 0], metrics, strict=True):
        title, unit, _, _ = METRICS[metric]
        for label, (timestamps, values) in _series(rows, metric, display_timezone).items():
            axis.plot(timestamps, values, label=label, linewidth=1.4)
        axis.set_facecolor(PANEL_BACKGROUND)
        axis.set_title(title, color=TEXT_COLOR)
        axis.set_ylabel(unit, color=TEXT_COLOR)
        axis.set_xlim(display_start, display_end)
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M", tz=display_timezone))
        axis.grid(color=GRID_COLOR, alpha=0.7)
        axis.tick_params(colors=MUTED_TEXT_COLOR)
        for spine in axis.spines.values():
            spine.set_color(GRID_COLOR)
        if axis.lines:
            axis.legend(
                loc="upper left",
                bbox_to_anchor=(1.01, 1),
                facecolor=PANEL_BACKGROUND,
                edgecolor=GRID_COLOR,
                labelcolor=TEXT_COLOR,
                fontsize="small",
            )
        else:
            axis.text(
                0.5,
                0.5,
                "No samples in the selected time range.",
                ha="center",
                va="center",
                transform=axis.transAxes,
                color=MUTED_TEXT_COLOR,
            )
    axes[-1, 0].set_xlabel(f"Time: {_timezone_label(display_timezone)}", color=TEXT_COLOR)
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
        figure.update_yaxes(
            title_text=unit,
            fixedrange=True,
            gridcolor=GRID_COLOR,
            zerolinecolor=GRID_COLOR,
            color=MUTED_TEXT_COLOR,
            row=metric_index + 1,
            col=1,
        )

    figure.update_xaxes(
        range=[display_start, display_end],
        fixedrange=False,
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        color=MUTED_TEXT_COLOR,
        showspikes=True,
        spikecolor=ACCENT_COLOR,
        spikemode="across",
        spikesnap="cursor",
        spikethickness=1,
    )
    figure.update_layout(
        title="GPU Metrics",
        height=max(440, 225 * len(metrics)),
        hovermode="x unified",
        dragmode="pan",
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=PANEL_BACKGROUND,
        font={"color": TEXT_COLOR},
        hoverlabel={
            "bgcolor": PANEL_BACKGROUND,
            "bordercolor": GRID_COLOR,
            "font": {"color": TEXT_COLOR},
        },
        legend={
            "x": 1.01,
            "xanchor": "left",
            "y": 1,
            "yanchor": "top",
            "bgcolor": PANEL_BACKGROUND,
            "bordercolor": GRID_COLOR,
            "borderwidth": 1,
        },
        margin={"l": 70, "r": 320, "t": 65, "b": 60},
        annotations=[
            *figure.layout.annotations,
            {
                "text": "Time: drag to pan, wheel zoom, hold Left/Right or A/D to pan, Up/Down or W/S to zoom",
                "x": 0,
                "xref": "paper",
                "y": -0.08,
                "yref": "paper",
                "showarrow": False,
                "xanchor": "left",
                "font": {"color": MUTED_TEXT_COLOR},
            },
        ],
    )
    for annotation in figure.layout.annotations:
        annotation.font.color = annotation.font.color or TEXT_COLOR
    figure.update_xaxes(title_text=f"Time: {_timezone_label(display_timezone)}", row=len(metrics), col=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        figure.to_html(
            full_html=True,
            include_plotlyjs=True,
            post_script=_keyboard_controls_script(),
            config=_plotly_config(),
        ),
        encoding="utf-8",
    )


def _plotly_config() -> dict[str, object]:
    return {
        "displaylogo": False,
        "responsive": True,
        "scrollZoom": False,
        "modeBarButtonsToRemove": [
            "zoomIn2d",
            "zoomOut2d",
            "autoScale2d",
            "select2d",
            "lasso2d",
        ],
    }


def _keyboard_controls_script() -> str:
    return """
const plot = document.getElementById('{plot_id}');
let navigationSpeedMultiplier = 1.5;
const themes = {
  light: {
    background: '#ffffff',
    panel: '#f7f8fa',
    grid: '#d8dde5',
    text: '#1f2937',
    muted: '#64748b',
    accent: '#2563eb',
  },
  dark: {
    background: '#15171a',
    panel: '#1d2025',
    grid: '#343941',
    text: '#c8d0da',
    muted: '#8d98a5',
    accent: '#8ab4f8',
  },
};
let currentTheme = 'light';
function themeUpdate(theme) {
  const update = {
    paper_bgcolor: theme.background,
    plot_bgcolor: theme.panel,
    'font.color': theme.text,
    'hoverlabel.bgcolor': theme.panel,
    'hoverlabel.bordercolor': theme.grid,
    'hoverlabel.font.color': theme.text,
    'legend.bgcolor': theme.panel,
    'legend.bordercolor': theme.grid,
  };
  Object.keys(plot.layout).forEach((key) => {
    if (/^xaxis\\d*$/.test(key) || /^yaxis\\d*$/.test(key)) {
      update[`${key}.gridcolor`] = theme.grid;
      update[`${key}.zerolinecolor`] = theme.grid;
      update[`${key}.color`] = theme.muted;
    }
    if (/^xaxis\\d*$/.test(key)) {
      update[`${key}.spikecolor`] = theme.accent;
    }
  });
  plot.layout.annotations.forEach((annotation, index) => {
    update[`annotations[${index}].font.color`] =
      annotation.text.startsWith('Time: drag') ? theme.muted : theme.text;
  });
  return update;
}
function applyTheme(name) {
  currentTheme = name;
  const theme = themes[name];
  document.body.style.background = theme.background;
  Object.assign(document.querySelector('#gpu-navigation-controls').style, {
    color: theme.text,
    background: theme.panel,
    borderColor: theme.grid,
  });
  document.querySelector('#gpu-theme-toggle').textContent =
    name === 'light' ? 'Theme: Light' : 'Theme: Dark';
  Plotly.relayout(plot, themeUpdate(theme));
}
function createNavigationControls() {
  const controls = document.createElement('div');
  controls.id = 'gpu-navigation-controls';
  controls.innerHTML = `
    <label>
      <span>Keyboard speed</span>
      <input id="gpu-navigation-speed" type="range" min="0.5" max="3" step="0.25" value="1.5">
      <output id="gpu-navigation-speed-value">1.5x</output>
    </label>
    <button id="gpu-theme-toggle" type="button">Theme: Light</button>
  `;
  Object.assign(controls.style, {
    position: 'fixed',
    top: '12px',
    right: '16px',
    zIndex: '1000',
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
    padding: '6px 10px',
    color: '#1f2937',
    background: '#f7f8fa',
    border: '1px solid #d8dde5',
    borderRadius: '4px',
    font: '12px system-ui, sans-serif',
  });
  const slider = controls.querySelector('#gpu-navigation-speed');
  const value = controls.querySelector('#gpu-navigation-speed-value');
  const toggle = controls.querySelector('#gpu-theme-toggle');
  Object.assign(controls.querySelector('label').style, {
    display: 'flex',
    alignItems: 'center',
    gap: '8px',
  });
  Object.assign(toggle.style, {
    padding: '3px 7px',
    border: '1px solid #d8dde5',
    borderRadius: '3px',
    color: 'inherit',
    background: 'transparent',
    cursor: 'pointer',
  });
  slider.addEventListener('input', () => {
    navigationSpeedMultiplier = Number(slider.value);
    value.textContent = `${slider.value}x`;
  });
  toggle.addEventListener('click', () => {
    applyTheme(currentTheme === 'light' ? 'dark' : 'light');
  });
  document.body.appendChild(controls);
}
createNavigationControls();
function getTimeRange() {
  const range = plot.layout.xaxis.range;
  if (!range || range.length !== 2) {
    return null;
  }
  return [new Date(range[0]).getTime(), new Date(range[1]).getTime()];
}
function relayoutTimeRange(nextStart, nextEnd) {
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
}
function zoomTimeRange(start, end, factor, anchor = (start + end) / 2) {
  relayoutTimeRange(
    anchor - (anchor - start) * factor,
    anchor + (end - anchor) * factor,
  );
}
const PAN_SPEED_RATIO_PER_SECOND = 0.7;
const ZOOM_SPEED_PER_SECOND = 1.35;
const heldNavigationKeys = new Set();
let navigationAnimationFrame = null;
let navigationLastFrame = null;
function directionForPanKey(key) {
  if (key === 'ArrowLeft' || key === 'a') {
    return 1;
  }
  if (key === 'ArrowRight' || key === 'd') {
    return -1;
  }
  return 0;
}
function directionForZoomKey(key) {
  if (key === 'ArrowUp' || key === 'w') {
    return -1;
  }
  if (key === 'ArrowDown' || key === 's') {
    return 1;
  }
  return 0;
}
function activeDirection(directionForKey) {
  return [...heldNavigationKeys].reduce((direction, key) => direction + directionForKey(key), 0);
}
function panTimeRange(direction, deltaSeconds) {
  const range = getTimeRange();
  if (!range || direction === 0) {
    return;
  }
  const [start, end] = range;
  const shift = direction * (end - start) * PAN_SPEED_RATIO_PER_SECOND *
    navigationSpeedMultiplier * deltaSeconds;
  relayoutTimeRange(start + shift, end + shift);
}
function zoomTimeRangeContinuously(direction, deltaSeconds) {
  const range = getTimeRange();
  if (!range || direction === 0) {
    return;
  }
  const [start, end] = range;
  zoomTimeRange(
    start,
    end,
    Math.exp(direction * ZOOM_SPEED_PER_SECOND * navigationSpeedMultiplier * deltaSeconds),
  );
}
function animateNavigation(timestamp) {
  if (heldNavigationKeys.size === 0) {
    navigationAnimationFrame = null;
    navigationLastFrame = null;
    return;
  }
  if (navigationLastFrame !== null) {
    const deltaSeconds = (timestamp - navigationLastFrame) / 1000;
    panTimeRange(activeDirection(directionForPanKey), deltaSeconds);
    zoomTimeRangeContinuously(activeDirection(directionForZoomKey), deltaSeconds);
  }
  navigationLastFrame = timestamp;
  navigationAnimationFrame = requestAnimationFrame(animateNavigation);
}
function startContinuousNavigation() {
  if (navigationAnimationFrame === null && heldNavigationKeys.size > 0) {
    navigationLastFrame = null;
    navigationAnimationFrame = requestAnimationFrame(animateNavigation);
  }
}
document.addEventListener('keydown', (event) => {
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'a', 'd', 'w', 's'].includes(key)) {
    return;
  }
  if (event.altKey || event.ctrlKey || event.metaKey ||
      ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName)) {
    return;
  }
  heldNavigationKeys.add(key);
  startContinuousNavigation();
  event.preventDefault();
});
document.addEventListener('keyup', (event) => {
  const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
  if (!heldNavigationKeys.delete(key)) {
    return;
  }
  event.preventDefault();
});
window.addEventListener('blur', () => {
  heldNavigationKeys.clear();
});
plot.addEventListener('wheel', (event) => {
  const track = [...plot.querySelectorAll('.nsewdrag')].find((candidate) => {
    const bounds = candidate.getBoundingClientRect();
    return event.clientX >= bounds.left && event.clientX <= bounds.right &&
      event.clientY >= bounds.top && event.clientY <= bounds.bottom;
  });
  if (!track) {
    return;
  }
  const range = getTimeRange();
  if (!range) {
    return;
  }
  const [start, end] = range;
  const bounds = track.getBoundingClientRect();
  const ratio = Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width));
  const anchor = start + (end - start) * ratio;
  zoomTimeRange(start, end, Math.exp(event.deltaY * 0.0015), anchor);
  event.preventDefault();
}, { passive: false });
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
