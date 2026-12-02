"""Read structured journal and training records with useful input errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

Row = dict[str, Any]


def read_jsonl(path: Path) -> list[Row]:
    rows = []
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}, line {number}. {error.msg}") from error
            if not isinstance(row, dict):
                raise TypeError(f"{path}, line {number} requires a JSON object.")
            rows.append(row)
    return rows
