"""Prepare immutable source membership for traffic journal training."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from src.dtld_adapter import load_observations
from src.evaluate import read_jsonl
from src.experiment import (
    read_json,
    runtime_metadata,
    write_json,
    write_jsonl,
)
from src.study_data import build_manifest

DEFAULT_COUNTS = {
    "pilot_count": 8,
    "development_count": 48,
    "test_count": 180,
    "review_count": 75,
    "extreme_count": 20,
}


def init_config(
    path: Path, data_root: Path, *, train_labels: Path, test_labels: Path
) -> None:
    if path.exists():
        raise ValueError(f"Configuration already exists at {path}.")
    write_json(
        path,
        {
            "data_root": str(data_root.resolve()),
            "train_labels": str(train_labels.resolve()),
            "test_labels": str(test_labels.resolve()),
            "seed": 5037,
            **DEFAULT_COUNTS,
            "max_size": [1024, 512],
        },
    )


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _signature(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def _preparation(config: dict) -> dict:
    keys = (
        "data_root",
        "train_labels",
        "test_labels",
        "seed",
        "max_size",
        *DEFAULT_COUNTS,
    )
    return {key: config[key] for key in keys}


def _stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class Study:
    def __init__(self, config_path: Path, directory: Path):
        self.config = read_json(config_path)
        self.directory = directory.resolve()
        self.manifest_path = self.directory / "manifest.jsonl"
        self.data_root = Path(self.config["data_root"])
        self.max_size = tuple(self.config["max_size"])
        if len(self.max_size) != 2 or min(self.max_size) < 3:
            raise ValueError(
                "Provide positive width and height bounds of at least three."
            )
        self.seed = self.config["seed"]

    def _inventory(self):
        return {item.observation_id: item for item in load_observations(self.data_root)}

    def _manifest(self, split: str | None = None) -> list[dict]:
        prepared = read_json(self.directory / "preparation.json")
        if prepared["configuration"] != _preparation(self.config) or prepared[
            "manifest"
        ] != _digest(self.manifest_path):
            raise ValueError(
                "Preparation settings or manifest changed. Prepare a new run directory."
            )
        rows = read_jsonl(self.manifest_path)
        return [row for row in rows if row["split"] == split] if split else rows

    def prepare(self) -> None:
        if (self.directory / "preparation.json").exists():
            raise ValueError(
                "This run already has a manifest. Use a new run directory to change selection."
            )
        train_labels = Path(self.config["train_labels"])
        test_labels = Path(self.config["test_labels"])
        rows, exclusions = build_manifest(
            self.data_root,
            train_labels,
            test_labels,
            seed=self.seed,
            max_size=self.max_size,
            **{key: self.config[key] for key in DEFAULT_COUNTS},
        )
        write_jsonl(self.manifest_path, rows)
        write_json(
            self.directory / "preparation.json",
            {
                "configuration": _preparation(self.config),
                "manifest": _digest(self.manifest_path),
                "official_split_digests": {
                    "train": _digest(train_labels),
                    "test": _digest(test_labels),
                },
                "exclusions": exclusions,
                "runtime": runtime_metadata(),
                "created_at": _stamp(),
            },
        )
