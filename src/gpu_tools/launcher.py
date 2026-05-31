from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
from typing import Sequence

from .config import GpuConfig, LauncherConfig, load_settings
from .database import Database, utc_now_iso
from .file_lock import AlreadyRunningError, FileLock
from .gpu_selector import is_idle, select_snapshots, should_query_index
from .nvml_client import GpuSnapshot, NvmlClient, collect_snapshots

LOGGER = logging.getLogger("gpu-launcher")


@dataclass
class IdleTracker:
    config: LauncherConfig
    idle_since: dict[str, float] = field(default_factory=dict)

    def update(self, snapshots: Sequence[GpuSnapshot], now: float) -> list[GpuSnapshot]:
        idle_snapshots = []
        present_uuids = {snapshot.uuid for snapshot in snapshots}
        for uuid in tuple(self.idle_since):
            if uuid not in present_uuids:
                del self.idle_since[uuid]

        for snapshot in snapshots:
            if not is_idle(snapshot, self.config):
                self.idle_since.pop(snapshot.uuid, None)
                continue
            self.idle_since.setdefault(snapshot.uuid, now)
            if now - self.idle_since[snapshot.uuid] >= self.config.idle_for_seconds:
                idle_snapshots.append(snapshot)
        return sorted(idle_snapshots, key=lambda snapshot: snapshot.index)


def _is_process_running(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def recover_interrupted_launcher_runs(database: Database) -> int:
    ended_at = utc_now_iso()
    interrupted_count = 0
    for run in database.fetch_running_launcher_runs():
        if _is_process_running(run["pid"]):
            raise RuntimeError(
                f"Launcher run {run['id']} still has live child process {run['pid']}; "
                "refusing to start another launcher"
            )
        if database.mark_launcher_run_interrupted(run["id"], ended_at=ended_at):
            interrupted_count += 1
    return interrupted_count


def resolve_script_path(script: str, working_directory: Path) -> Path:
    script_path = Path(script).expanduser()
    if not script_path.is_absolute():
        script_path = working_directory / script_path
    script_path = script_path.resolve()
    if not script_path.is_file():
        raise ValueError(f"Target script does not exist or is not a file: {script_path}")
    return script_path


def _selected_snapshots(client: NvmlClient, gpu_config: GpuConfig) -> list[GpuSnapshot]:
    snapshots, errors = collect_snapshots(
        client,
        lambda index: should_query_index(index, gpu_config),
    )
    for error in errors:
        LOGGER.warning("GPU query failed for index %s: %s", error.index, error.message)
    return select_snapshots(snapshots, gpu_config)


def wait_for_gpus(
    client: NvmlClient,
    gpu_config: GpuConfig,
    launcher_config: LauncherConfig,
    stopping: threading.Event,
) -> list[GpuSnapshot]:
    tracker = IdleTracker(launcher_config)
    while not stopping.is_set():
        snapshots = _selected_snapshots(client, gpu_config)
        eligible = tracker.update(snapshots, time.monotonic())
        if len(eligible) >= launcher_config.required_gpu_count:
            # Re-read immediately before launch to narrow the claim race window.
            preflight = _selected_snapshots(client, gpu_config)
            eligible = tracker.update(preflight, time.monotonic())
            if len(eligible) >= launcher_config.required_gpu_count:
                return eligible[: launcher_config.required_gpu_count]
        stopping.wait(launcher_config.poll_interval_seconds)
    return []


def _terminate_child(process: subprocess.Popen[bytes], timeout_seconds: float = 10.0) -> None:
    if process.poll() is not None:
        return
    LOGGER.warning("Stopping child process %s", process.pid)
    if os.name != "nt":
        os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        LOGGER.warning("Child process %s did not stop; killing it", process.pid)
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait()


def run_script(
    *,
    shell: str,
    script_path: Path,
    script_arguments: Sequence[str],
    working_directory: Path,
    snapshots: Sequence[GpuSnapshot],
    database: Database,
    stopping: threading.Event,
) -> int:
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(snapshot.index) for snapshot in snapshots)
    environment["GPU_TOOLS_SELECTED_UUIDS"] = ",".join(snapshot.uuid for snapshot in snapshots)
    started_at = utc_now_iso()
    process = subprocess.Popen(
        [shell, str(script_path), *script_arguments],
        cwd=working_directory,
        env=environment,
        start_new_session=os.name != "nt",
    )
    try:
        run_id = database.create_launcher_run(
            script_path=script_path,
            working_directory=working_directory,
            arguments=script_arguments,
            snapshots=snapshots,
            pid=process.pid,
            started_at=started_at,
        )
    except Exception:
        _terminate_child(process)
        raise
    LOGGER.info("Started child process %s on GPU indices %s", process.pid, environment["CUDA_VISIBLE_DEVICES"])
    while process.poll() is None:
        if stopping.wait(0.5):
            _terminate_child(process)
            break
    exit_code = int(process.wait())
    database.finish_launcher_run(run_id, exit_code=exit_code, ended_at=utc_now_iso())
    LOGGER.info("Child process %s exited with code %s", process.pid, exit_code)
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch a shell script after GPUs remain idle long enough.")
    parser.add_argument("--config", help="TOML configuration file. Defaults are used when omitted.")
    parser.add_argument("--cwd", help="Child working directory. Defaults to the launcher's current directory.")
    parser.add_argument("--shell", default="bash", help="Shell executable used to run the target script.")
    parser.add_argument("--once", action="store_true", help="Exit after the first target script finishes.")
    parser.add_argument("--verbose", action="store_true", help="Enable informational logging.")
    parser.add_argument("script", help="Target .sh script path, resolved relative to --cwd.")
    parser.add_argument("script_arguments", nargs=argparse.REMAINDER, help="Arguments forwarded to the target script.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        settings = load_settings(args.config)
        working_directory = Path(args.cwd).expanduser().resolve() if args.cwd else Path.cwd().resolve()
        if not working_directory.is_dir():
            raise ValueError(f"Working directory does not exist: {working_directory}")
        script_path = resolve_script_path(args.script, working_directory)
        database = Database(settings.storage.database)
        database.initialize()
        stopping = threading.Event()

        def request_stop(signum: int, frame: object) -> None:
            LOGGER.info("Received signal %s; stopping", signum)
            stopping.set()

        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)

        with FileLock(settings.launcher.lock_file, "launcher"):
            interrupted_count = recover_interrupted_launcher_runs(database)
            if interrupted_count:
                LOGGER.warning("Marked %d stale launcher runs as interrupted", interrupted_count)
            with NvmlClient() as client:
                while not stopping.is_set():
                    snapshots = wait_for_gpus(client, settings.gpus, settings.launcher, stopping)
                    if not snapshots:
                        break
                    run_script(
                        shell=args.shell,
                        script_path=script_path,
                        script_arguments=args.script_arguments,
                        working_directory=working_directory,
                        snapshots=snapshots,
                        database=database,
                        stopping=stopping,
                    )
                    if args.once or stopping.is_set():
                        break
                    stopping.wait(settings.launcher.cooldown_after_exit_seconds)
    except AlreadyRunningError as exc:
        LOGGER.error("%s", exc)
        return 2
    except Exception:
        LOGGER.exception("GPU launcher failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
