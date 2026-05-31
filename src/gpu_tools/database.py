from __future__ import annotations

from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import TYPE_CHECKING, Iterator

if TYPE_CHECKING:
    from .nvml_client import GpuQueryError, GpuSnapshot


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS gpu_inventory (
                    uuid TEXT PRIMARY KEY,
                    gpu_index INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    memory_total_mib INTEGER NOT NULL,
                    last_seen_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS gpu_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sampled_at TEXT NOT NULL,
                    gpu_uuid TEXT NOT NULL,
                    gpu_index INTEGER NOT NULL,
                    memory_used_mib INTEGER NOT NULL,
                    memory_free_mib INTEGER NOT NULL,
                    gpu_util_percent INTEGER NOT NULL,
                    memory_util_percent INTEGER NOT NULL,
                    temperature_c INTEGER,
                    power_draw_mw INTEGER,
                    power_limit_mw INTEGER,
                    fan_speed_percent INTEGER,
                    FOREIGN KEY (gpu_uuid) REFERENCES gpu_inventory(uuid),
                    UNIQUE (sampled_at, gpu_uuid)
                );

                CREATE INDEX IF NOT EXISTS idx_gpu_metrics_sampled_at
                ON gpu_metrics(sampled_at);

                CREATE INDEX IF NOT EXISTS idx_gpu_metrics_uuid_sampled_at
                ON gpu_metrics(gpu_uuid, sampled_at);

                CREATE TABLE IF NOT EXISTS gpu_query_errors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sampled_at TEXT NOT NULL,
                    gpu_index INTEGER,
                    operation TEXT NOT NULL,
                    message TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS launcher_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    script_path TEXT NOT NULL,
                    working_directory TEXT NOT NULL,
                    arguments_json TEXT NOT NULL,
                    selected_gpu_uuids_json TEXT NOT NULL,
                    selected_gpu_indices_json TEXT NOT NULL,
                    pid INTEGER,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    exit_code INTEGER,
                    status TEXT NOT NULL
                );
                """
            )

    def record_sample(
        self,
        sampled_at: str,
        snapshots: Iterable[GpuSnapshot],
        errors: Iterable[GpuQueryError] = (),
    ) -> None:
        with self.connect() as connection:
            for snapshot in snapshots:
                connection.execute(
                    """
                    INSERT INTO gpu_inventory(uuid, gpu_index, name, memory_total_mib, last_seen_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(uuid) DO UPDATE SET
                        gpu_index = excluded.gpu_index,
                        name = excluded.name,
                        memory_total_mib = excluded.memory_total_mib,
                        last_seen_at = excluded.last_seen_at
                    """,
                    (
                        snapshot.uuid,
                        snapshot.index,
                        snapshot.name,
                        snapshot.memory_total_mib,
                        sampled_at,
                    ),
                )
                connection.execute(
                    """
                    INSERT OR REPLACE INTO gpu_metrics(
                        sampled_at, gpu_uuid, gpu_index, memory_used_mib,
                        memory_free_mib, gpu_util_percent, memory_util_percent,
                        temperature_c, power_draw_mw, power_limit_mw,
                        fan_speed_percent
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sampled_at,
                        snapshot.uuid,
                        snapshot.index,
                        snapshot.memory_used_mib,
                        snapshot.memory_free_mib,
                        snapshot.gpu_util_percent,
                        snapshot.memory_util_percent,
                        snapshot.temperature_c,
                        snapshot.power_draw_mw,
                        snapshot.power_limit_mw,
                        snapshot.fan_speed_percent,
                    ),
                )

            for error in errors:
                connection.execute(
                    """
                    INSERT INTO gpu_query_errors(sampled_at, gpu_index, operation, message)
                    VALUES (?, ?, ?, ?)
                    """,
                    (sampled_at, error.index, error.operation, error.message),
                )

    def prune_samples_before(self, cutoff: str) -> tuple[int, int]:
        with self.connect() as connection:
            metrics = connection.execute(
                "DELETE FROM gpu_metrics WHERE sampled_at < ?",
                (cutoff,),
            ).rowcount
            errors = connection.execute(
                "DELETE FROM gpu_query_errors WHERE sampled_at < ?",
                (cutoff,),
            ).rowcount
        return metrics, errors

    def create_launcher_run(
        self,
        *,
        script_path: Path,
        working_directory: Path,
        arguments: Sequence[str],
        snapshots: Sequence[GpuSnapshot],
        pid: int,
        started_at: str,
    ) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO launcher_runs(
                    script_path, working_directory, arguments_json,
                    selected_gpu_uuids_json, selected_gpu_indices_json,
                    pid, started_at, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'running')
                """,
                (
                    str(script_path),
                    str(working_directory),
                    json.dumps(list(arguments)),
                    json.dumps([snapshot.uuid for snapshot in snapshots]),
                    json.dumps([snapshot.index for snapshot in snapshots]),
                    pid,
                    started_at,
                ),
            )
            return int(cursor.lastrowid)

    def finish_launcher_run(self, run_id: int, *, exit_code: int, ended_at: str) -> None:
        status = "succeeded" if exit_code == 0 else "failed"
        with self.connect() as connection:
            connection.execute(
                """
                UPDATE launcher_runs
                SET ended_at = ?, exit_code = ?, status = ?
                WHERE id = ?
                """,
                (ended_at, exit_code, status, run_id),
            )

    def fetch_running_launcher_runs(self) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return list(
                connection.execute(
                    """
                    SELECT id, pid
                    FROM launcher_runs
                    WHERE status = 'running' AND ended_at IS NULL
                    ORDER BY id
                    """
                )
            )

    def mark_launcher_run_interrupted(self, run_id: int, *, ended_at: str) -> bool:
        with self.connect() as connection:
            changed = connection.execute(
                """
                UPDATE launcher_runs
                SET ended_at = ?, status = 'interrupted'
                WHERE id = ? AND status = 'running' AND ended_at IS NULL
                """,
                (ended_at, run_id),
            ).rowcount
        return changed == 1

    def fetch_metrics(self, start: str, end: str) -> list[sqlite3.Row]:
        with self.connect() as connection:
            return list(
                connection.execute(
                    """
                    SELECT
                        metrics.sampled_at,
                        metrics.gpu_uuid,
                        metrics.gpu_index,
                        inventory.name,
                        metrics.memory_used_mib,
                        metrics.memory_free_mib,
                        metrics.gpu_util_percent,
                        metrics.memory_util_percent,
                        metrics.temperature_c,
                        metrics.power_draw_mw,
                        metrics.power_limit_mw,
                        metrics.fan_speed_percent
                    FROM gpu_metrics AS metrics
                    JOIN gpu_inventory AS inventory ON inventory.uuid = metrics.gpu_uuid
                    WHERE metrics.sampled_at >= ? AND metrics.sampled_at <= ?
                    ORDER BY metrics.sampled_at, metrics.gpu_index
                    """,
                    (start, end),
                )
            )
