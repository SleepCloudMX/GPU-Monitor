from pathlib import Path
import tempfile
import unittest

from gpu_tools.config import load_settings


class LoadSettingsTest(unittest.TestCase):
    def test_resolves_paths_relative_to_config_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.toml"
            config_path.write_text(
                """
                [storage]
                database = "./data/stats.sqlite3"

                [gpus]
                exclude = ["GPU-broken", 3]

                [launcher]
                lock_file = "./run/launcher.lock"
                """,
                encoding="utf-8",
            )

            settings = load_settings(config_path)

            self.assertEqual(settings.storage.database, (Path(directory) / "data/stats.sqlite3").resolve())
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


if __name__ == "__main__":
    unittest.main()
