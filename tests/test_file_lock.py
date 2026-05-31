from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from gpu_tools.file_lock import AlreadyRunningError, FileLock


class FileLockTest(unittest.TestCase):
    def test_rejects_second_lock_for_same_path(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "monitor.lock"
            with FileLock(path, "monitor"):
                with self.assertRaisesRegex(
                    AlreadyRunningError,
                    "Another monitor holds lock file",
                ):
                    with FileLock(path, "monitor"):
                        pass

    def test_allows_reacquiring_released_lock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "monitor.lock"
            with FileLock(path, "monitor"):
                pass
            with FileLock(path, "monitor"):
                pass
