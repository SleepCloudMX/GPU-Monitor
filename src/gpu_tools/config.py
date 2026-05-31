from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias
import tomllib

GpuSelector: TypeAlias = int | str
DEFAULT_CONFIG_FILENAMES = ("config.toml", "config.example.toml")


@dataclass(frozen=True)
class StorageConfig:
    database: Path
    retention_days: int = 365


@dataclass(frozen=True)
class GpuConfig:
    include: tuple[GpuSelector, ...] = ()
    exclude: tuple[GpuSelector, ...] = ()


@dataclass(frozen=True)
class MonitorConfig:
    interval_seconds: float = 60.0
    lock_file: Path = Path("var/gpu-monitor.lock")


@dataclass(frozen=True)
class LauncherConfig:
    poll_interval_seconds: float = 10.0
    idle_for_seconds: float = 60.0
    required_gpu_count: int = 1
    min_free_memory_mib: int = 20_000
    max_gpu_util_percent: int = 10
    cooldown_after_exit_seconds: float = 300.0
    lock_file: Path = Path("var/gpu-launcher.lock")


@dataclass(frozen=True)
class Settings:
    storage: StorageConfig
    gpus: GpuConfig
    monitor: MonitorConfig
    launcher: LauncherConfig


def _path_from(base_dir: Path, value: object, key: str) -> Path:
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _selectors(value: object, key: str) -> tuple[GpuSelector, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    selectors: list[GpuSelector] = []
    for selector in value:
        if isinstance(selector, bool) or not isinstance(selector, (int, str)):
            raise ValueError(f"{key} entries must be UUID strings or integer indices")
        if isinstance(selector, int) and selector < 0:
            raise ValueError(f"{key} indices must not be negative")
        if isinstance(selector, str) and not selector:
            raise ValueError(f"{key} UUID strings must not be empty")
        selectors.append(selector)
    return tuple(selectors)


def _section(data: dict[str, Any], key: str) -> dict[str, Any]:
    section = data.get(key, {})
    if not isinstance(section, dict):
        raise ValueError(f"[{key}] must be a TOML table")
    return section


def _positive_number(value: object, key: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a number")
    if value < 0 or (not allow_zero and value == 0):
        relation = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{key} must be {relation}")
    return float(value)


def _integer(value: object, key: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer")
    if value < minimum:
        raise ValueError(f"{key} must be >= {minimum}")
    return value


def _percentage(value: object, key: str) -> int:
    percentage = _integer(value, key)
    if percentage > 100:
        raise ValueError(f"{key} must be <= 100")
    return percentage


def _discover_config_path(base_dir: Path) -> Path | None:
    for filename in DEFAULT_CONFIG_FILENAMES:
        candidate = base_dir / filename
        if candidate.is_file():
            return candidate
    return None


def load_settings(config_path: str | Path | None = None) -> Settings:
    if config_path is None:
        base_dir = Path.cwd().resolve()
        discovered_path = _discover_config_path(base_dir)
        if discovered_path is None:
            data: dict[str, Any] = {}
        else:
            with discovered_path.open("rb") as config_file:
                data = tomllib.load(config_file)
    else:
        path = Path(config_path).expanduser().resolve()
        base_dir = path.parent
        with path.open("rb") as config_file:
            data = tomllib.load(config_file)

    storage = _section(data, "storage")
    gpus = _section(data, "gpus")
    monitor = _section(data, "monitor")
    launcher = _section(data, "launcher")

    database = _path_from(base_dir, storage.get("database", "./var/gpu_stats.sqlite3"), "storage.database")
    monitor_lock_file = _path_from(
        base_dir,
        monitor.get("lock_file", "./var/gpu-monitor.lock"),
        "monitor.lock_file",
    )
    launcher_lock_file = _path_from(
        base_dir,
        launcher.get("lock_file", "./var/gpu-launcher.lock"),
        "launcher.lock_file",
    )

    return Settings(
        storage=StorageConfig(
            database=database,
            retention_days=_integer(
                storage.get("retention_days", 365),
                "storage.retention_days",
                minimum=1,
            ),
        ),
        gpus=GpuConfig(
            include=_selectors(gpus.get("include", []), "gpus.include"),
            exclude=_selectors(gpus.get("exclude", []), "gpus.exclude"),
        ),
        monitor=MonitorConfig(
            interval_seconds=_positive_number(
                monitor.get("interval_seconds", 60),
                "monitor.interval_seconds",
            ),
            lock_file=monitor_lock_file,
        ),
        launcher=LauncherConfig(
            poll_interval_seconds=_positive_number(
                launcher.get("poll_interval_seconds", 10),
                "launcher.poll_interval_seconds",
            ),
            idle_for_seconds=_positive_number(
                launcher.get("idle_for_seconds", 60),
                "launcher.idle_for_seconds",
                allow_zero=True,
            ),
            required_gpu_count=_integer(
                launcher.get("required_gpu_count", 1),
                "launcher.required_gpu_count",
                minimum=1,
            ),
            min_free_memory_mib=_integer(
                launcher.get("min_free_memory_mib", 20_000),
                "launcher.min_free_memory_mib",
            ),
            max_gpu_util_percent=_percentage(
                launcher.get("max_gpu_util_percent", 10),
                "launcher.max_gpu_util_percent",
            ),
            cooldown_after_exit_seconds=_positive_number(
                launcher.get("cooldown_after_exit_seconds", 300),
                "launcher.cooldown_after_exit_seconds",
                allow_zero=True,
            ),
            lock_file=launcher_lock_file,
        ),
    )
