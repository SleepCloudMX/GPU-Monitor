from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import tempfile
import unittest

from gpu_tools.database import Database
from gpu_tools.nvml_client import GpuQueryError, GpuSnapshot
from gpu_tools.plot import (
    _display_time,
    _filter_rows,
    _plotly_config,
    _series,
    _timezone_label,
    render_chart,
    render_html,
)


def snapshot() -> GpuSnapshot:
    return GpuSnapshot(
        index=0,
        uuid="GPU-test",
        name="Test GPU",
        memory_total_mib=40_000,
        memory_used_mib=10_000,
        memory_free_mib=30_000,
        gpu_util_percent=25,
        memory_util_percent=15,
        temperature_c=51,
        power_draw_mw=75_000,
        power_limit_mw=250_000,
        fan_speed_percent=None,
    )


class DatabaseTest(unittest.TestCase):
    def test_records_metrics_errors_and_launcher_run(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Database(Path(directory) / "stats.sqlite3")
            database.initialize()
            sampled_at = "2026-05-31T12:00:00+00:00"
            database.record_sample(
                sampled_at,
                [snapshot()],
                [GpuQueryError(index=2, operation="snapshot", message="broken")],
            )
            run_id = database.create_launcher_run(
                script_path=Path("/tmp/job.sh"),
                working_directory=Path("/tmp"),
                arguments=["--example"],
                snapshots=[snapshot()],
                pid=123,
                started_at=sampled_at,
            )
            database.finish_launcher_run(run_id, exit_code=0, ended_at="2026-05-31T12:01:00+00:00")

            rows = database.fetch_metrics(sampled_at, sampled_at)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["gpu_uuid"], "GPU-test")
            with database.connect() as connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM gpu_query_errors").fetchone()[0], 1)
                run = connection.execute("SELECT * FROM launcher_runs").fetchone()
            self.assertEqual(run["status"], "succeeded")
            self.assertEqual(run["exit_code"], 0)

    def test_renders_png_chart(self) -> None:
        row = {
            "sampled_at": "2026-05-31T12:00:00+00:00",
            "gpu_uuid": "GPU-test",
            "gpu_index": 0,
            "name": "Test GPU",
            "memory_used_mib": 10_000,
            "memory_free_mib": 30_000,
            "gpu_util_percent": 25,
            "memory_util_percent": 15,
            "temperature_c": 51,
            "power_draw_mw": 75_000,
            "power_limit_mw": 250_000,
            "fan_speed_percent": None,
        }
        start = datetime(2026, 5, 31, 11, tzinfo=timezone.utc)
        end = start + timedelta(hours=2)

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "chart.png"
            render_chart([row], ["gpu_util_percent", "power_draw_w"], start, end, output_path)

            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)

    def test_prunes_expired_metrics_and_query_errors(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Database(Path(directory) / "stats.sqlite3")
            database.initialize()
            database.record_sample(
                "2025-05-30T12:00:00+00:00",
                [snapshot()],
                [GpuQueryError(index=2, operation="snapshot", message="old")],
            )
            database.record_sample(
                "2025-05-31T12:00:00+00:00",
                [snapshot()],
                [GpuQueryError(index=2, operation="snapshot", message="current")],
            )

            deleted = database.prune_samples_before("2025-05-31T12:00:00+00:00")

            self.assertEqual(deleted, (1, 1))
            self.assertEqual(len(database.fetch_metrics("2025-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00")), 1)
            with database.connect() as connection:
                error = connection.execute("SELECT * FROM gpu_query_errors").fetchone()
            self.assertEqual(error["message"], "current")

    def test_marks_unfinished_launcher_runs_as_interrupted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database = Database(Path(directory) / "stats.sqlite3")
            database.initialize()
            run_id = database.create_launcher_run(
                script_path=Path("/tmp/job.sh"),
                working_directory=Path("/tmp"),
                arguments=[],
                snapshots=[snapshot()],
                pid=123,
                started_at="2026-05-31T12:00:00+00:00",
            )

            running = database.fetch_running_launcher_runs()
            changed = database.mark_launcher_run_interrupted(
                run_id,
                ended_at="2026-05-31T13:00:00+00:00"
            )

            self.assertEqual([run["id"] for run in running], [run_id])
            self.assertTrue(changed)
            with database.connect() as connection:
                run = connection.execute("SELECT * FROM launcher_runs WHERE id = ?", (run_id,)).fetchone()
            self.assertEqual(run["status"], "interrupted")
            self.assertEqual(run["ended_at"], "2026-05-31T13:00:00+00:00")
            self.assertIsNone(run["exit_code"])

    def test_filters_chart_rows_by_uuid_or_index(self) -> None:
        rows = [
            {"gpu_uuid": "GPU-a", "gpu_index": 0},
            {"gpu_uuid": "GPU-b", "gpu_index": 1},
        ]

        self.assertEqual(_filter_rows(rows, ["GPU-a"]), [rows[0]])
        self.assertEqual(_filter_rows(rows, ["1"]), [rows[1]])

    def test_uses_short_gpu_label(self) -> None:
        row = {
            "sampled_at": "2026-05-31T12:00:00+00:00",
            "gpu_uuid": "GPU-test",
            "gpu_index": 0,
            "name": "Test GPU",
            "gpu_util_percent": 25,
        }

        self.assertEqual(list(_series([row], "gpu_util_percent")), ["GPU 0: Test GPU"])

    def test_converts_stored_utc_time_to_display_timezone(self) -> None:
        display_timezone = timezone(timedelta(hours=8))

        displayed = _display_time(datetime(2026, 5, 31, 12, tzinfo=timezone.utc), display_timezone)

        self.assertEqual(displayed.isoformat(), "2026-05-31T20:00:00+08:00")
        self.assertEqual(_timezone_label(display_timezone), "UTC+08:00")

    def test_renders_interactive_html_chart(self) -> None:
        row = {
            "sampled_at": "2026-05-31T12:00:00+00:00",
            "gpu_uuid": "GPU-test",
            "gpu_index": 0,
            "name": "Test GPU",
            "gpu_util_percent": 25,
        }
        start = datetime(2026, 5, 31, 11, tzinfo=timezone.utc)
        end = start + timedelta(hours=2)

        with tempfile.TemporaryDirectory() as directory:
            output_path = Path(directory) / "chart.html"
            render_html([row], ["gpu_util_percent"], start, end, output_path)
            html = output_path.read_text(encoding="utf-8")

            self.assertIn("GPU 0: Test GPU", html)
            self.assertIn("GPU-test", html)
            self.assertIn("ArrowUp", html)
            self.assertIn("Plotly.relayout", html)
            self.assertIn('"fixedrange":true', html)
            self.assertIn('"dragmode":"pan"', html)
            self.assertIn("wheel zoom", html)
            self.assertIn("'a', 'd', 'w', 's'", html)
            self.assertNotIn("PAN_STEP_RATIO", html)
            self.assertIn("key === 'ArrowRight' || key === 'd'", html)
            self.assertIn("return -1", html)
            self.assertIn("requestAnimationFrame(animateNavigation)", html)
            self.assertIn("Math.exp(event.deltaY * 0.0015)", html)
            self.assertIn("gpu-navigation-speed", html)
            self.assertIn("navigationSpeedMultiplier = 1.5", html)
            self.assertIn("plot.querySelectorAll('.nsewdrag')", html)
            self.assertIn("if (!track)", html)
            self.assertIn("gpu-theme-toggle", html)
            self.assertIn("Theme: Light", html)
            self.assertIn("currentTheme = 'light'", html)
            self.assertIn("applyTheme(currentTheme === 'light' ? 'dark' : 'light')", html)
            self.assertIn('"paper_bgcolor":"#ffffff"', html)

    def test_disables_plotly_scroll_zoom_for_custom_time_axis_zoom(self) -> None:
        config = _plotly_config()

        self.assertFalse(config["scrollZoom"])
        self.assertTrue(config["responsive"])


if __name__ == "__main__":
    unittest.main()
