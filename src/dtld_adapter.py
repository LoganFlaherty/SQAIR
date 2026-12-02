"""Read local observations using the official DTLD library."""

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from dtld_parsing.driveu_dataset import DriveuDatabase, DriveuImage


class DatasetReadError(ValueError):
    """A dataset record or camera frame could not be read."""


@dataclass(frozen=True)
class Observation:
    observation_id: str
    relative_path: str
    file_path: Path
    label_file: Path
    city: str
    route: str
    sequence_id: str
    timestamp_raw: str
    labels: tuple[dict, ...]

    @property
    def exists(self) -> bool:
        return self.file_path.is_file()


def _camera_suffix(source_path: str) -> PurePosixPath:
    if not isinstance(source_path, str):
        raise DatasetReadError("Camera path must be a string.")
    path = PurePosixPath(source_path.replace("\\", "/"))
    if ".." in path.parts or len(path.parts) < 4:
        raise DatasetReadError(f"Invalid camera path: {source_path}")
    suffix = PurePosixPath(*path.parts[-4:])
    if any(":" in part or "\0" in part for part in suffix.parts):
        raise DatasetReadError(f"Invalid camera path: {source_path}")
    if not suffix.name.endswith("_k0.tiff"):
        raise DatasetReadError(f"Expected a camera TIFF: {source_path}")
    return suffix


def _local_camera_path(data_root: Path, suffix: PurePosixPath) -> Path:
    candidates = [
        data_root.joinpath(*suffix.parts).resolve(),
        data_root.joinpath(suffix.parts[0], *suffix.parts).resolve(),
    ]
    for candidate in candidates:
        if not candidate.is_relative_to(data_root):
            raise DatasetReadError(f"Camera path leaves the dataset root: {suffix}")
    existing = [candidate for candidate in candidates if candidate.is_file()]
    if len(existing) > 1:
        raise DatasetReadError(f"Multiple local files match camera path: {suffix}")
    return existing[0] if existing else candidates[0]


def _label_files(data_root: Path, label_file: Path | None) -> list[Path]:
    if label_file is not None:
        path = label_file.resolve()
        if not path.is_file():
            raise DatasetReadError(f"Label file does not exist: {path}")
        return [path]

    label_directories = [
        data_root / "DTLD_Labels_v2.0" / "v2.0",
        data_root / "DTLD_labels_v2.0" / "v2.0",
        data_root / "DTLD_Labels_v2.0",
        data_root / "DTLD_labels_v2.0",
        data_root / "v2.0",
        data_root,
    ]
    for directory in label_directories:
        city_files = sorted(
            path
            for path in directory.glob("*.json")
            if not path.stem.startswith("DTLD_") and (data_root / path.stem).is_dir()
        )
        if city_files:
            return city_files
    raise DatasetReadError(
        "No city label files match the downloaded city folders. "
        "Provide a label file with --labels."
    )


def _timestamp_records(label_file: Path) -> list[tuple[str, str]]:
    try:
        with label_file.open(encoding="utf-8") as stream:
            payload = json.load(stream, parse_float=str, parse_int=str)
        records = []
        for image in payload["images"]:
            timestamp = image["time_stamp"]
            if not isinstance(timestamp, str) or not Decimal(timestamp).is_finite():
                raise DatasetReadError("A source timestamp is missing or nonfinite.")
            records.append((image["image_path"], timestamp))
        return records
    except (
        OSError,
        KeyError,
        TypeError,
        InvalidOperation,
        json.JSONDecodeError,
    ) as error:
        raise DatasetReadError(
            f"Cannot read metadata from {label_file}: {error}"
        ) from error


def load_observations(
    data_root: Path, label_file: Path | None = None
) -> list[Observation]:
    """Load metadata lazily, rebasing paths after the upstream parser runs."""
    data_root = data_root.resolve()
    if not data_root.is_dir():
        raise DatasetReadError(f"Dataset directory does not exist: {data_root}")

    observations = []
    seen_paths = set()
    for metadata_path in _label_files(data_root, label_file):
        timestamps = _timestamp_records(metadata_path)
        database = DriveuDatabase(str(metadata_path))
        try:
            if not database.open():
                raise DatasetReadError(
                    f"The DTLD reader could not open {metadata_path}"
                )
        except (SystemExit, OSError, KeyError, TypeError, ValueError) as error:
            raise DatasetReadError(f"Cannot load {metadata_path}: {error}") from error
        if len(database.images) != len(timestamps):
            raise DatasetReadError(
                f"Inconsistent metadata record count: {metadata_path}"
            )
        for image, (source_path, timestamp) in zip(
            database.images, timestamps, strict=True
        ):
            suffix = _camera_suffix(source_path)
            relative_path = suffix.as_posix()
            if relative_path in seen_paths:
                raise DatasetReadError(f"Repeated observation: {relative_path}")
            seen_paths.add(relative_path)
            labels = tuple(
                {
                    "x": label.x,
                    "y": label.y,
                    "w": label.width,
                    "h": label.height,
                    "attributes": dict(label.attributes),
                    "unique_id": label.unique_id,
                    "track_id": label.track_id,
                }
                for label in image.objects
            )
            observations.append(
                Observation(
                    observation_id=hashlib.sha256(
                        b"DTLD_v2.0\0" + relative_path.encode("utf-8")
                    ).hexdigest(),
                    relative_path=relative_path,
                    file_path=_local_camera_path(data_root, suffix),
                    label_file=metadata_path.resolve(),
                    city=suffix.parts[0],
                    route=suffix.parts[1],
                    sequence_id=PurePosixPath(*suffix.parts[:3]).as_posix(),
                    timestamp_raw=timestamp,
                    labels=labels,
                )
            )
    return sorted(observations, key=lambda observation: observation.relative_path)


def decode_observation(observation: Observation) -> np.ndarray:
    """Return unannotated BGR pixels through the official camera decoder."""
    if not observation.exists:
        raise DatasetReadError(f"Camera file does not exist: {observation.file_path}")
    image = DriveuImage()
    image.file_path = str(observation.file_path)
    try:
        success, pixels = image.get_image()
    except (SystemExit, OSError, ValueError, cv2.error) as error:
        raise DatasetReadError(
            f"Cannot decode {observation.file_path}: {error}"
        ) from error
    if (
        not success
        or not isinstance(pixels, np.ndarray)
        or pixels.ndim != 3
        or pixels.shape[2] != 3
        or pixels.dtype != np.uint8
        or pixels.size == 0
    ):
        raise DatasetReadError(
            f"Unexpected decoded camera format: {observation.file_path}"
        )
    return pixels
