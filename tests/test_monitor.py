from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gpu_tools.file_lock import AlreadyRunningError
from gpu_tools.monitor import main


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
