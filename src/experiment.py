"""Share routing decisions, artifact serialization and runtime metadata."""

from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

SMALL_ONLY = "small_only"
LARGE_ONLY = "large_only"
ADAPTIVE = "adaptive"
UNCERTAINTY_ONLY = "adaptive_without_quality"
POLICIES = (SMALL_ONLY, LARGE_ONLY, ADAPTIVE, UNCERTAINTY_ONLY)


@dataclass(frozen=True)
class Decision:
    status: str
    final_caption: str | None
    selected_model: str | None
    route_reasons: tuple[str, ...]


def _json_line(row: dict) -> str:
    return json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    with pending.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(_json_line(row))
            stream.flush()
    pending.replace(path)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def runtime_metadata() -> dict:
    packages = {}
    for name in (
        "numpy",
        "opencv-python",
        "opencv-contrib-python",
        "Pillow",
        "dtld-parsing",
        "torch",
        "torchvision",
        "transformers",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return {
        "platform": platform.platform(),
        "python": sys.version,
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "packages": packages,
    }
