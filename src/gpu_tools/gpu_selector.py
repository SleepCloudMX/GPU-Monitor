from __future__ import annotations

from collections.abc import Iterable

from .config import GpuConfig, GpuSelector, LauncherConfig
from .nvml_client import GpuSnapshot


def _matches(snapshot: GpuSnapshot, selector: GpuSelector) -> bool:
    if isinstance(selector, int):
        return snapshot.index == selector
    return snapshot.uuid == selector


def should_query_index(index: int, config: GpuConfig) -> bool:
    if index in (selector for selector in config.exclude if isinstance(selector, int)):
        return False

    integer_includes = tuple(selector for selector in config.include if isinstance(selector, int))
    has_uuid_include = any(isinstance(selector, str) for selector in config.include)
    if integer_includes and not has_uuid_include:
        return index in integer_includes
    return True


def select_snapshots(snapshots: Iterable[GpuSnapshot], config: GpuConfig) -> list[GpuSnapshot]:
    selected = []
    for snapshot in snapshots:
        if config.include and not any(_matches(snapshot, selector) for selector in config.include):
            continue
        if any(_matches(snapshot, selector) for selector in config.exclude):
            continue
        selected.append(snapshot)
    return selected


def is_idle(snapshot: GpuSnapshot, config: LauncherConfig) -> bool:
    return (
        snapshot.memory_free_mib >= config.min_free_memory_mib
        and snapshot.gpu_util_percent <= config.max_gpu_util_percent
    )
