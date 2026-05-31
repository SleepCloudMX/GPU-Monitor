# systemd Services

Use absolute paths in service files. The examples below assume the repository
is installed at `/opt/gpu-monitor`, the `ai` Conda environment belongs to
`example-user`, and `config.toml` is stored in the repository root. Adjust
those paths and the Linux user before installing either service.

## Monitor

Create `/etc/systemd/system/gpu-monitor.service`:

```ini
[Unit]
Description=Record NVIDIA GPU metrics
After=multi-user.target

[Service]
Type=simple
User=example-user
WorkingDirectory=/opt/gpu-monitor
ExecStart=/home/example-user/miniconda3/envs/ai/bin/gpu-monitor --config /opt/gpu-monitor/config.toml
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Enable and start it:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now gpu-monitor.service
systemctl status gpu-monitor.service
journalctl -u gpu-monitor.service -f
```

## Launcher

Create `/etc/systemd/system/gpu-launcher.service` when an idle-triggered job
should remain available after reboot:

```ini
[Unit]
Description=Launch a script when NVIDIA GPUs remain idle
After=multi-user.target

[Service]
Type=simple
User=example-user
WorkingDirectory=/opt/gpu-monitor
ExecStart=/home/example-user/miniconda3/envs/ai/bin/gpu-launcher --config /opt/gpu-monitor/config.toml ./jobs/start_training.sh
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
```

The launcher invokes its target script relative to `WorkingDirectory`. Keep
the target script's main process in the foreground so the launcher can record
its real end time.
