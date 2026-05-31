from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pynvml

MIB = 1024 * 1024


@dataclass(frozen=True)
class GpuSnapshot:
    index: int
    uuid: str
    name: str
    memory_total_mib: int
    memory_used_mib: int
    memory_free_mib: int
    gpu_util_percent: int
    memory_util_percent: int
    temperature_c: int | None
    power_draw_mw: int | None
    power_limit_mw: int | None
    fan_speed_percent: int | None


@dataclass(frozen=True)
class GpuQueryError:
    index: int | None
    operation: str
    message: str


def _text(value: str | bytes) -> str:
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


def _optional_uint(call: Callable[[], int]) -> int | None:
    try:
        return int(call())
    except pynvml.NVMLError:
        return None


class NvmlClient:
    """Read-only wrapper around the NVML calls used by this project."""

    def __init__(self) -> None:
        self._initialized = False

    def __enter__(self) -> NvmlClient:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def open(self) -> None:
        if not self._initialized:
            pynvml.nvmlInit()
            self._initialized = True

    def close(self) -> None:
        if self._initialized:
            pynvml.nvmlShutdown()
            self._initialized = False

    def device_count(self) -> int:
        return int(pynvml.nvmlDeviceGetCount())

    def snapshot(self, index: int) -> GpuSnapshot:
        handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
        return GpuSnapshot(
            index=index,
            uuid=_text(pynvml.nvmlDeviceGetUUID(handle)),
            name=_text(pynvml.nvmlDeviceGetName(handle)),
            memory_total_mib=int(memory.total // MIB),
            memory_used_mib=int(memory.used // MIB),
            memory_free_mib=int(memory.free // MIB),
            gpu_util_percent=int(utilization.gpu),
            memory_util_percent=int(utilization.memory),
            temperature_c=_optional_uint(
                lambda: pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            ),
            power_draw_mw=_optional_uint(lambda: pynvml.nvmlDeviceGetPowerUsage(handle)),
            power_limit_mw=_optional_uint(lambda: pynvml.nvmlDeviceGetPowerManagementLimit(handle)),
            fan_speed_percent=_optional_uint(lambda: pynvml.nvmlDeviceGetFanSpeed(handle)),
        )


def collect_snapshots(
    client: NvmlClient,
    should_query_index: Callable[[int], bool],
) -> tuple[list[GpuSnapshot], list[GpuQueryError]]:
    snapshots: list[GpuSnapshot] = []
    errors: list[GpuQueryError] = []
    try:
        count = client.device_count()
    except Exception as exc:
        return snapshots, [GpuQueryError(index=None, operation="device_count", message=str(exc))]

    for index in range(count):
        if not should_query_index(index):
            continue
        try:
            snapshots.append(client.snapshot(index))
        except Exception as exc:
            errors.append(GpuQueryError(index=index, operation="snapshot", message=str(exc)))
    return snapshots, errors
