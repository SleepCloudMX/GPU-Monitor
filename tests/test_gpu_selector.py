import unittest

from gpu_tools.config import GpuConfig, LauncherConfig
from gpu_tools.gpu_selector import select_snapshots, should_query_index
from gpu_tools.launcher import IdleTracker
from gpu_tools.nvml_client import GpuSnapshot


def snapshot(index: int, uuid: str, *, free: int = 30_000, util: int = 0) -> GpuSnapshot:
    return GpuSnapshot(
        index=index,
        uuid=uuid,
        name=f"GPU {index}",
        memory_total_mib=40_000,
        memory_used_mib=40_000 - free,
        memory_free_mib=free,
        gpu_util_percent=util,
        memory_util_percent=0,
        temperature_c=40,
        power_draw_mw=50_000,
        power_limit_mw=250_000,
        fan_speed_percent=None,
    )


class GpuSelectorTest(unittest.TestCase):
    def test_excludes_index_before_query(self) -> None:
        config = GpuConfig(exclude=(1,))
        self.assertTrue(should_query_index(0, config))
        self.assertFalse(should_query_index(1, config))

    def test_selects_uuid_and_excludes_index(self) -> None:
        config = GpuConfig(include=("GPU-a", "GPU-b"), exclude=(1,))
        selected = select_snapshots([snapshot(0, "GPU-a"), snapshot(1, "GPU-b")], config)
        self.assertEqual([item.uuid for item in selected], ["GPU-a"])


class IdleTrackerTest(unittest.TestCase):
    def test_requires_continuous_idle_duration(self) -> None:
        tracker = IdleTracker(
            LauncherConfig(
                idle_for_seconds=60,
                min_free_memory_mib=20_000,
                max_gpu_util_percent=10,
            )
        )
        gpu = snapshot(0, "GPU-a")
        self.assertEqual(tracker.update([gpu], now=100), [])
        self.assertEqual(tracker.update([gpu], now=159), [])
        self.assertEqual(tracker.update([gpu], now=160), [gpu])

    def test_resets_timer_when_gpu_becomes_busy(self) -> None:
        tracker = IdleTracker(
            LauncherConfig(
                idle_for_seconds=60,
                min_free_memory_mib=20_000,
                max_gpu_util_percent=10,
            )
        )
        tracker.update([snapshot(0, "GPU-a")], now=100)
        tracker.update([snapshot(0, "GPU-a", util=90)], now=130)
        self.assertEqual(tracker.update([snapshot(0, "GPU-a")], now=160), [])


if __name__ == "__main__":
    unittest.main()
