# GPU Monitor

Lightweight NVIDIA GPU monitoring, interactive visualization, and
idle-triggered script launching for a single Linux server. GPU Monitor uses
`nvidia-ml-py` to read the NVML library provided by the NVIDIA driver and does
not initialize CUDA.

## Commands

Install into a virtual environment:

```bash
conda activate ai
python -m pip install .
cp config.example.toml config.toml
```

Record one sample or run the monitor continuously:

```bash
gpu-monitor --once
gpu-monitor
```

Generate an interactive HTML chart for a time range:

```bash
gpu-plot \
  --from "2026-05-01T00:00:00+08:00" \
  --to "2026-05-02T00:00:00+08:00" \
  --gpu GPU-example-uuid \
  --output var/gpu_metrics.html
```

Repeat `--gpu` to draw multiple selected devices. Its value can be a GPU UUID
or a zero-based GPU index. Omit it to draw all recorded GPUs. The HTML file is
self-contained and can be opened directly in a browser without a server or
network connection. Drag with the left mouse button to pan through time. Use
the mouse wheel over a chart track to zoom around the pointer. Scrolling over
the legend or page background keeps the normal page scroll behavior. The
vertical metric scale stays fixed. Use the compact speed slider in the upper
right corner to tune keyboard navigation. The HTML defaults to a light theme;
use the adjacent theme button to switch between light and dark backgrounds.
Samples are stored in UTC and displayed in the local timezone of the machine
that runs `gpu-plot`.
The arrow keys and Perfetto-style `WASD` aliases provide time-axis controls:

```text
Left / Right or A / D  smoothly move curves left / right while held
Up / Down or W / S     smoothly zoom in / out while held
MouseWheel             zoom around the pointer
```

Use a `.png` output suffix when a static image is more convenient:

```bash
gpu-plot --config config.toml --output var/gpu_metrics.png
```

Wait for idle capacity and invoke a script:

```bash
gpu-launcher ./jobs/start_training.sh --epochs 10
```

The launcher resolves `./jobs/start_training.sh` from its current directory
when it starts. The child shell keeps that same working directory. Relative
paths used inside the target script therefore remain relative to the directory
where `gpu-launcher` was started. Use `--cwd` to set this explicitly for
service managers:

```bash
gpu-launcher --cwd /home/user/project ./jobs/start_training.sh
```

The selected physical GPU indices are passed to the child process through
`CUDA_VISIBLE_DEVICES`. UUIDs are also available as a comma-separated
`GPU_TOOLS_SELECTED_UUIDS` environment variable.

Target scripts should keep their primary process in the foreground. A script
that starts work with `&` and exits immediately prevents the launcher from
recording the real end time.

## Configuration

Paths in the TOML configuration file are resolved relative to that file.
When `--config` is omitted, each command looks for `config.toml` in its current
working directory and then falls back to `config.example.toml`. If neither
file exists, built-in defaults are used. Pass `--config` explicitly when
running from another directory or through a service manager.
GPU selectors can be UUID strings or zero-based integer indices:

```toml
[gpus]
include = []
exclude = ["GPU-broken-uuid", 3]
```

An empty `include` list selects all queryable GPUs. Integer indices are useful
for excluding a damaged device whose UUID cannot be read, but UUIDs are more
stable across driver and host configuration changes.

The launcher checks current NVML values independently from the one-minute
monitor samples. It starts a script only after enough GPUs continuously satisfy
both the free-memory and utilization thresholds for `idle_for_seconds`.

By default, the monitor retains the most recent 365 days of samples and GPU
query errors. It prunes older rows when it starts and once per day while it is
running. Change `[storage].retention_days` in `config.toml` to use a different
retention window. Query failures are always stored in SQLite; the monitor also
logs the first failure for each GPU operation immediately and repeated failures
at most once per hour.

## Runtime Files

Runtime data belongs under `var/`:

```text
var/gpu_stats.sqlite3
var/gpu-monitor.lock
var/gpu-launcher.lock
```

SQLite stores GPU samples, per-device query errors, and launcher run history.
The monitor and launcher lock files prevent duplicate processes of the same
kind using the same config from running at the same time. They cannot prevent
another user or scheduler from claiming a GPU at the same moment, so shared
servers should still use a scheduler when one is available.

When a launcher starts, unfinished run records left behind by a previous
launcher process are marked as `interrupted` if their child processes have
already stopped. If a recorded child process is still running, the new
launcher refuses to start another job until the situation is resolved.

For long-running deployments, see [systemd Services](docs/systemd.md).

## Development

```bash
conda activate ai
python -m pip install -e .
python -m pytest
python -m compileall src
```
