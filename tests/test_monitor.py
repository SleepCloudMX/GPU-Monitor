from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from gpu_tools.file_lock import AlreadyRunningError
from gpu_tools.monitor import QueryErrorReporter, main, prune_expired_data
from gpu_tools.nvml_client import GpuQueryError


class MonitorMainTest(unittest.TestCase):
    @patch("gpu_tools.monitor.signal.signal")
    @patch(
        "gpu_tools.monitor.FileLock",
        side_effect=AlreadyRunningError("Another monitor holds lock file"),
    )
    def test_returns_2_when_monitor_lock_is_held(
        self,
        _file_lock: object,
        _signal: object,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.toml"
            config_path.write_text("", encoding="utf-8")
            self.assertEqual(main(["--config", str(config_path), "--once"]), 2)


class QueryErrorReporterTest(unittest.TestCase):
    def test_reports_first_error_and_throttles_repeated_errors(self) -> None:
        reporter = QueryErrorReporter(interval_seconds=3600)
        error = GpuQueryError(index=2, operation="snapshot", message="broken")

        with self.assertLogs("gpu-monitor", level="WARNING") as logs:
            reporter.report([error], now=0)
            reporter.report([error], now=3599)
            reporter.report([error], now=3600)

        self.assertEqual(len(logs.output), 2)
        self.assertIn("GPU query failed for index 2 during snapshot: broken", logs.output[0])


class PruneExpiredDataTest(unittest.TestCase):
    def test_prunes_rows_older_than_retention_window(self) -> None:
        database = Mock()
        database.prune_samples_before.return_value = (2, 1)

        deleted = prune_expired_data(
            database,
            365,
            now=datetime(2026, 5, 31, 12, tzinfo=timezone.utc),
        )

        self.assertEqual(deleted, (2, 1))
        database.prune_samples_before.assert_called_once_with("2025-05-31T12:00:00+00:00")
