from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import logging
import signal
import threading
import time

from .config import Settings, load_settings
from .database import Database, utc_now_iso
from .file_lock import AlreadyRunningError, FileLock
from .gpu_selector import select_snapshots, should_query_index
from .nvml_client import GpuQueryError, NvmlClient, collect_snapshots

LOGGER = logging.getLogger("gpu-monitor")
RETENTION_PRUNE_INTERVAL_SECONDS = 24 * 60 * 60
QUERY_ERROR_REPORT_INTERVAL_SECONDS = 60 * 60


@dataclass
class QueryErrorReporter:
    interval_seconds: float = QUERY_ERROR_REPORT_INTERVAL_SECONDS
    _last_reported_at: dict[tuple[int | None, str], float] = field(default_factory=dict)

    def report(self, errors: list[GpuQueryError], *, now: float | None = None) -> None:
        current = time.monotonic() if now is None else now
        for error in errors:
            key = (error.index, error.operation)
            last_reported_at = self._last_reported_at.get(key)
            if last_reported_at is not None and current - last_reported_at < self.interval_seconds:
                continue
            LOGGER.warning(
                "GPU query failed for index %s during %s: %s",
                error.index,
                error.operation,
                error.message,
            )
            self._last_reported_at[key] = current


def prune_expired_data(
    database: Database,
    retention_days: int,
    *,
    now: datetime | None = None,
) -> tuple[int, int]:
    current = datetime.now(timezone.utc) if now is None else now
    cutoff = (current - timedelta(days=retention_days)).isoformat(timespec="seconds")
    deleted = database.prune_samples_before(cutoff)
    LOGGER.info(
        "Pruned %d metric samples and %d query errors older than %s",
        deleted[0],
        deleted[1],
        cutoff,
    )
    return deleted


def sample_once(
    client: NvmlClient,
    database: Database,
    settings: Settings,
    error_reporter: QueryErrorReporter | None = None,
) -> int:
    sampled_at = utc_now_iso()
    snapshots, errors = collect_snapshots(
        client,
        lambda index: should_query_index(index, settings.gpus),
    )
    selected = select_snapshots(snapshots, settings.gpus)
    database.record_sample(sampled_at, selected, errors)
    if error_reporter is not None:
        error_reporter.report(errors)
    LOGGER.info("Recorded %d GPU samples and %d query errors", len(selected), len(errors))
    return len(selected)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Record lightweight NVIDIA GPU metrics through NVML.")
    parser.add_argument("--config", help="TOML configuration file. Defaults are used when omitted.")
    parser.add_argument("--once", action="store_true", help="Record one sample and exit.")
    parser.add_argument("--verbose", action="store_true", help="Enable informational logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = load_settings(args.config)
    database = Database(settings.storage.database)
    database.initialize()
    stopping = threading.Event()

    def request_stop(signum: int, frame: object) -> None:
        LOGGER.info("Received signal %s; stopping", signum)
        stopping.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    try:
        with FileLock(settings.monitor.lock_file, "monitor"), NvmlClient() as client:
            error_reporter = QueryErrorReporter()
            next_prune_at = 0.0
            while not stopping.is_set():
                now = time.monotonic()
                if now >= next_prune_at:
                    prune_expired_data(database, settings.storage.retention_days)
                    next_prune_at = now + RETENTION_PRUNE_INTERVAL_SECONDS
                sample_once(client, database, settings, error_reporter)
                if args.once:
                    break
                stopping.wait(settings.monitor.interval_seconds)
    except AlreadyRunningError as exc:
        LOGGER.error("%s", exc)
        return 2
    except Exception:
        LOGGER.exception("GPU monitor failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
