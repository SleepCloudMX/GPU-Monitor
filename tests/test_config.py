from pathlib import Path
from contextlib import chdir
import tempfile
import unittest

from gpu_tools.config import load_settings


class LoadSettingsTest(unittest.TestCase):
    def test_uses_config_toml_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base_dir = Path(directory)
            (base_dir / "config.toml").write_text("[monitor]\ninterval_seconds = 17\n", encoding="utf-8")
            (base_dir / "config.example.toml").write_text("[monitor]\ninterval_seconds = 42\n", encoding="utf-8")

            with chdir(base_dir):
                settings = load_settings()

            self.assertEqual(settings.monitor.interval_seconds, 17)

    def test_falls_back_to_example_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base_dir = Path(directory)
            (base_dir / "config.example.toml").write_text("[monitor]\ninterval_seconds = 42\n", encoding="utf-8")

            with chdir(base_dir):
                settings = load_settings()

            self.assertEqual(settings.monitor.interval_seconds, 42)

    def test_uses_built_in_defaults_without_config_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with chdir(directory):
                settings = load_settings()

            self.assertEqual(settings.monitor.interval_seconds, 60)
            self.assertEqual(settings.storage.retention_days, 365)

    def test_resolves_paths_relative_to_config_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.toml"
            config_path.write_text(
                """
                [storage]
                database = "./data/stats.sqlite3"
                retention_days = 30

                [gpus]
                exclude = ["GPU-broken", 3]

                [monitor]
                lock_file = "./run/monitor.lock"

                [launcher]
                lock_file = "./run/launcher.lock"
                """,
                encoding="utf-8",
            )

            settings = load_settings(config_path)

            self.assertEqual(settings.storage.database, (Path(directory) / "data/stats.sqlite3").resolve())
            self.assertEqual(settings.storage.retention_days, 30)
            self.assertEqual(settings.monitor.lock_file, (Path(directory) / "run/monitor.lock").resolve())
            self.assertEqual(settings.launcher.lock_file, (Path(directory) / "run/launcher.lock").resolve())
            self.assertEqual(settings.gpus.exclude, ("GPU-broken", 3))

    def test_rejects_boolean_gpu_selector(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.toml"
            config_path.write_text("[gpus]\nexclude = [true]\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "UUID strings or integer indices"):
                load_settings(config_path)

    def test_rejects_utilization_percentage_above_100(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.toml"
            config_path.write_text("[launcher]\nmax_gpu_util_percent = 101\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "<= 100"):
                load_settings(config_path)

    def test_rejects_non_positive_retention_days(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.toml"
            config_path.write_text("[storage]\nretention_days = 0\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "storage.retention_days must be >= 1"):
                load_settings(config_path)


if __name__ == "__main__":
    unittest.main()
