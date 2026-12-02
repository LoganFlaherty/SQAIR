"""Collect explicit image usability and caption judgments for gate calibration."""

from __future__ import annotations

import secrets
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock

from src.experiment import write_jsonl
from src.journal_quality import (
    OUTCOMES,
    load_quality_package,
    quality_review_summary,
    reviewed_quality_rows,
    signature,
)
from src.journal_scene_review import ReviewConflict, scene_review_server
from src.journal_single_training import _digest
from src.quality import QualityFeatures, SharpnessNormalization


class QualityReviewSession:
    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        self.scenes, self.metadata, _ = load_quality_package(self.directory)
        self.by_id = {row["observation_id"]: row for row in self.scenes}
        self.caption_only = self.metadata.get("review_mode") == "caption_only"
        self.normalization = SharpnessNormalization.fit(
            [QualityFeatures(**row["quality"]) for row in self.scenes]
        )
        self.metadata_sha256 = _digest(self.directory / "metadata.json")
        self.token = secrets.token_urlsafe(32)
        self.lock = RLock()
        self._rows()

    def _rows(self):
        if _digest(self.directory / "metadata.json") != self.metadata_sha256:
            raise ValueError("The quality review package changed.")
        load_quality_package(self.directory, check_models=False)
        return reviewed_quality_rows(self.directory, self.scenes)

    def snapshot(self):
        with self.lock:
            rows = self._rows()
            return {
                "token": self.token,
                "revision": signature(rows),
                "scenes": self.scenes,
                "reviews": rows,
                "summary": quality_review_summary(rows, caption_only=self.caption_only),
                "review_mode": "caption_only"
                if self.caption_only
                else "image_and_caption",
                "automatic_quality": {
                    "normalization": asdict(self.normalization),
                    "sharpness": {
                        row["observation_id"]: self.normalization.scale(
                            row["quality"]["laplacian_variance"]
                        )
                        for row in self.scenes
                    },
                },
            }

    def image_path(self, identity):
        if identity not in self.by_id:
            raise ValueError("Unknown quality review scene.")
        root = Path(self.metadata["source_directory"]).resolve()
        scene = self.by_id[identity]
        path = (root / scene["frame_path"]).resolve()
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or _digest(path) != scene["frame_sha256"]
        ):
            raise ValueError(
                "The quality review image changed or left its source study."
            )
        return path

    def save(self, payload):
        if not secrets.compare_digest(str(payload.get("token", "")), self.token):
            raise ValueError("The quality review token is invalid.")
        if set(payload) != {
            "token",
            "revision",
            "observation_id",
            "phase",
            "value",
            "notes",
        }:
            raise ValueError("Save only explicit human usability or caption judgments.")
        phase, value, notes = payload["phase"], payload["value"], payload["notes"]
        allowed = {"quality": ("usable", "unusable", "unclear"), "caption": OUTCOMES}
        if self.caption_only and phase == "quality":
            raise ValueError(
                "Image quality is measured automatically. Review the generated journal."
            )
        if (
            phase not in allowed
            or value not in allowed[phase]
            or not isinstance(notes, str)
            or len(notes) > 4096
        ):
            raise ValueError("Choose a valid human review answer and optional notes.")
        with self.lock:
            rows = self._rows()
            if signature(rows) != payload["revision"]:
                raise ReviewConflict(
                    "Another window changed the quality review. Reload before saving."
                )
            selected = next(
                (
                    row
                    for row in rows
                    if row["observation_id"] == payload["observation_id"]
                ),
                None,
            )
            if selected is None:
                raise ValueError("Unknown quality review scene.")
            timestamp = datetime.now(timezone.utc).isoformat()
            if phase == "quality":
                selected.update(
                    evidence_usable={
                        "usable": True,
                        "unusable": False,
                        "unclear": None,
                    }[value],
                    quality_reviewed=True,
                    quality_reviewed_at=timestamp,
                    caption_outcome=None,
                    caption_reviewed_at=None,
                    notes=notes,
                )
            else:
                if not self.caption_only and not selected["quality_reviewed"]:
                    raise ValueError(
                        "Judge image usability before viewing and judging the journal."
                    )
                if value == "useful" and (
                    (not self.caption_only and selected["evidence_usable"] is not True)
                    or not self.by_id[selected["observation_id"]]["has_caption"]
                ):
                    raise ValueError(
                        "A useful supported journal requires usable evidence and a published caption."
                    )
                selected.update(
                    caption_outcome=value, caption_reviewed_at=timestamp, notes=notes
                )
            write_jsonl(self.directory / "reviews.jsonl", rows)
            return self.snapshot()


def quality_review_server(directory: Path, port=8774):
    return scene_review_server(
        directory,
        port,
        session=QualityReviewSession(directory),
        page_path=Path(__file__).with_name("journal_scene_review.html"),
    )


def serve_quality_reviews(directory: Path, port=8774):
    server = quality_review_server(directory, port)
    print(f"Quality review ready at http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
