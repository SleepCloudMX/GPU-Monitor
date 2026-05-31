from __future__ import annotations

import argparse
import logging
import signal
import threading

from .config import Settings, load_settings
from .database import Database, utc_now_iso
from .file_lock import AlreadyRunningError, FileLock
from .gpu_selector import select_snapshots, should_query_index
from .nvml_client import NvmlClient, collect_snapshots

LOGGER = logging.getLogger("gpu-monitor")


def sample_once(client: NvmlClient, database: Database, settings: Settings) -> int:
    sampled_at = utc_now_iso()
    snapshots, errors = collect_snapshots(
        client,
        lambda index: should_query_index(index, settings.gpus),
    )
    selected = select_snapshots(snapshots, settings.gpus)
    database.record_sample(sampled_at, selected, errors)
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
            while not stopping.is_set():
                sample_once(client, database, settings)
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
