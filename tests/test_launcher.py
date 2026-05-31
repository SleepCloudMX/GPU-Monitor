from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from gpu_tools.database import Database
from gpu_tools.launcher import recover_interrupted_launcher_runs, resolve_script_path, run_script
from gpu_tools.nvml_client import GpuSnapshot


def snapshot() -> GpuSnapshot:
    return GpuSnapshot(
        index=2,
        uuid="GPU-test",
        name="Test GPU",
        memory_total_mib=40_000,
        memory_used_mib=10_000,
        memory_free_mib=30_000,
        gpu_util_percent=0,
        memory_util_percent=0,
        temperature_c=40,
        power_draw_mw=50_000,
        power_limit_mw=250_000,
        fan_speed_percent=None,
    )


class ResolveScriptPathTest(unittest.TestCase):
    def test_resolves_relative_to_launcher_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            working_directory = Path(directory)
            script = working_directory / "scripts" / "run.sh"
            script.parent.mkdir()
            script.write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            resolved = resolve_script_path("./scripts/run.sh", working_directory)

            self.assertEqual(resolved, script.resolve())


class RunScriptTest(unittest.TestCase):
    def test_records_run_and_uses_launcher_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            working_directory = Path(directory)
            script = working_directory / "job.py"
            script.write_text(
                """
from pathlib import Path
import os

Path("result.txt").write_text(
    os.environ["CUDA_VISIBLE_DEVICES"] + "\\n" +
    os.environ["GPU_TOOLS_SELECTED_UUIDS"],
    encoding="utf-8",
)
""",
                encoding="utf-8",
            )
            database = Database(working_directory / "stats.sqlite3")
            database.initialize()
            selected = [snapshot()]

            exit_code = run_script(
                shell=sys.executable,
                script_path=script,
                script_arguments=[],
                working_directory=working_directory,
                snapshots=selected,
                database=database,
                stopping=threading.Event(),
            )

            self.assertEqual(exit_code, 0)
            self.assertEqual((working_directory / "result.txt").read_text(encoding="utf-8"), "2\nGPU-test")
            with database.connect() as connection:
                run = connection.execute("SELECT * FROM launcher_runs").fetchone()
            self.assertEqual(run["status"], "succeeded")
            self.assertEqual(run["exit_code"], 0)
            self.assertEqual(run["working_directory"], str(working_directory))


class RecoverInterruptedLauncherRunsTest(unittest.TestCase):
    @patch("gpu_tools.launcher._is_process_running", return_value=False)
    def test_marks_run_interrupted_when_child_process_is_gone(self, _is_running: object) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Database(Path(directory) / "stats.sqlite3")
            database.initialize()
            database.create_launcher_run(
                script_path=Path("/tmp/job.sh"),
                working_directory=Path("/tmp"),
                arguments=[],
                snapshots=[snapshot()],
                pid=123,
                started_at="2026-05-31T12:00:00+00:00",
            )

            self.assertEqual(recover_interrupted_launcher_runs(database), 1)

    @patch("gpu_tools.launcher._is_process_running", return_value=True)
    def test_refuses_to_start_when_child_process_is_still_running(self, _is_running: object) -> None:
        database = Mock()
        database.fetch_running_launcher_runs.return_value = [{"id": 7, "pid": 123}]

        with self.assertRaisesRegex(RuntimeError, "still has live child process 123"):
            recover_interrupted_launcher_runs(database)


if __name__ == "__main__":
    unittest.main()
