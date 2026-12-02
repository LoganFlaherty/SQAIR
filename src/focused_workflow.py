"""Coordinate supervised traffic training, manual reviews and frozen evaluation."""

from __future__ import annotations

import hashlib
from pathlib import Path

from src.evaluate import read_jsonl
from src.experiment import (
    read_json,
)
from src.traffic_training_data import prepare_training_data
from src.workflow import Study


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _prepared(study: Study, directory: Path) -> tuple[list[dict], dict]:
    study._manifest()
    payload = read_json(directory / "preparation.json")
    if (
        payload["source_manifest"] != _digest(study.manifest_path)
        or payload["manifest"] != _digest(directory / "manifest.jsonl")
        or payload["crop_manifest"] != _digest(directory / "crops.jsonl")
    ):
        raise ValueError("Focused preparation or source membership changed.")
    if any(
        _digest(Path(path)) != digest
        for path, digest in payload["source_labels"].items()
    ):
        raise ValueError("Focused source annotations changed.")
    rows = read_jsonl(directory / "manifest.jsonl")
    seen, assignments = set(), {}
    for row in rows:
        key, sequence, split = row["observation_id"], row["sequence_id"], row["split"]
        if (
            key in seen
            or split not in {"train", "validation", "pilot", "test"}
            or sequence in assignments
            and assignments[sequence] != split
        ):
            raise ValueError(
                "Focused observations must have unique identities and disjoint sequences."
            )
        seen.add(key)
        assignments[sequence] = split
    return rows, payload


def _ensure_unfrozen(directory: Path) -> None:
    if (directory / "frozen.json").exists():
        raise ValueError(
            "Focused inputs are frozen. Use a separate run for further training."
        )


def prepare(
    study: Study,
    directory: Path,
    *,
    validation_fraction: float = 0.25,
    minimum_crop_size: int = 3,
) -> dict:
    return prepare_training_data(
        study,
        directory,
        validation_fraction=validation_fraction,
        minimum_crop_size=minimum_crop_size,
    )


def train_color(
    directory: Path,
    *,
    output_directory: Path | None = None,
    epochs: int = 30,
    batch_size: int = 64,
    seed: int = 5037,
    data_directory: Path | None = None,
) -> dict:
    from src.color_training import train_color_classifier

    _ensure_unfrozen(directory)
    return train_color_classifier(
        data_directory
        or (
            directory / "color_data"
            if (directory / "color_data" / "preparation.json").exists()
            else directory
        ),
        output_directory or directory / "color",
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
    )


def prepare_detector(
    study: Study,
    directory: Path,
    *,
    output_directory: Path | None = None,
    teacher_threshold: float = 0.7,
    max_train_frames: int | None = None,
    max_validation_frames: int | None = None,
) -> dict:
    from src.signal_training import prepare_signal_targets

    _ensure_unfrozen(directory)
    _prepared(study, directory)
    return prepare_signal_targets(
        study,
        directory,
        output_directory or directory / "detector",
        teacher_threshold=teacher_threshold,
        max_train_frames=max_train_frames,
        max_validation_frames=max_validation_frames,
    )


def train_detector(
    study: Study,
    directory: Path,
    *,
    output_directory: Path | None = None,
    epochs: int = 3,
    max_steps: int | None = None,
    settings=None,
    resume: bool = True,
) -> dict:
    from src.signal_training import train_signal_detector

    _ensure_unfrozen(directory)
    _prepared(study, directory)
    return train_signal_detector(
        study,
        directory,
        output_directory or directory / "detector",
        epochs=epochs,
        max_steps=max_steps,
        settings=settings,
        resume=resume,
    )


def run_focused(args) -> dict:
    study = Study(
        Path(args.config).expanduser().resolve(), Path(args.run_dir).expanduser()
    )
    directory = Path(args.directory).expanduser().resolve()
    stage = args.stage
    if stage == "grade-captions":
        from src.experiment_data import grade_experiment_data

        return grade_experiment_data(study.data_root, directory)
    if stage == "export-experiment-data":
        from src.experiment_data import export_experiment_data

        return export_experiment_data(study, directory)
    if stage == "compare-policies":
        from src.policy_comparison import run_policy_comparison

        return run_policy_comparison(
            study,
            directory,
            output_directory=args.output_directory,
            repetitions=args.repetitions,
        )
    options = lambda names: {
        name: getattr(args, name)
        for name in names
        if hasattr(args, name) and getattr(args, name) is not None
    }
    if stage == "prepare":
        return prepare(
            study, directory, **options(("validation_fraction", "minimum_crop_size"))
        )
    if stage == "train-color":
        return train_color(
            directory,
            **options(
                ("output_directory", "epochs", "batch_size", "seed", "data_directory")
            ),
        )
    if stage == "prepare-color-crops":
        from src.color_training import prepare_detector_crops

        _ensure_unfrozen(directory)
        _prepared(study, directory)
        return prepare_detector_crops(
            study, directory, directory / "detector", directory / "color_data"
        )
    if stage == "calibrate-color":
        from src.color_training import calibrate_detector_colors

        _ensure_unfrozen(directory)
        _prepared(study, directory)
        return calibrate_detector_colors(
            args.color_directory, args.validation_directory, args.output_directory
        )
    if stage == "prepare-detector":
        return prepare_detector(
            study,
            directory,
            **options(
                (
                    "output_directory",
                    "teacher_threshold",
                    "max_train_frames",
                    "max_validation_frames",
                )
            ),
        )
    if stage == "train-detector":
        return train_detector(
            study, directory, **options(("output_directory", "epochs", "max_steps"))
        )
    if stage == "select-detector":
        from src.signal_training import select_signal_detector

        _ensure_unfrozen(directory)
        _prepared(study, directory)
        return select_signal_detector(study, directory, directory / "detector")
    if stage == "nearby-profile":
        from src.nearby_map import NearbySettings, save_nearby_profile

        return save_nearby_profile(
            directory,
            NearbySettings(
                **options(
                    (
                        "minimum_height_fraction",
                        "minimum_area_fraction",
                        "risk_height_fraction",
                        "center_left_fraction",
                        "center_right_fraction",
                        "minimum_front_height_fraction",
                        "minimum_front_bottom_fraction",
                        "exclude_ego_vehicle",
                    )
                )
            ),
        )
    if stage == "prepare-journals":
        from src.journal_data import prepare_journal_annotations

        return prepare_journal_annotations(
            study, directory, **options(("output_directory",))
        )
    if stage == "prepare-journal-training":
        from src.journal_training import prepare_journal_training

        return prepare_journal_training(
            study, directory, **options(("output_directory",))
        )
    if stage == "prepare-single-features":
        from src.journal_single_training import prepare_single_features

        return prepare_single_features(
            study, directory, **options(("output_directory",))
        )
    if stage == "prepare-grounded-features":
        from src.journal_grounded_training import prepare_grounded_features

        return prepare_grounded_features(
            study, directory, **options(("output_directory",))
        )
    if stage == "train-grounded-journal":
        from src.journal_grounded_training import train_grounded_journal

        return train_grounded_journal(
            directory,
            **options(("epochs", "batch_size", "max_steps", "output_directory")),
        )
    if stage == "evaluate-grounded-journal":
        from src.journal_grounded_training import evaluate_grounded_journal

        return evaluate_grounded_journal(
            directory, **options(("model_directory", "output_directory"))
        )
    if stage == "grounded-accuracy-report":
        from src.journal_grounded_training import report_grounded_accuracy

        return report_grounded_accuracy(
            directory, **options(("journal_path", "output_directory"))
        )
    if stage == "prepare-review50":
        from src.journal_review_study import prepare_review_study

        return prepare_review_study(
            study, directory, **options(("review_count", "seed"))
        )
    if stage == "train-review50":
        from src.journal_review_study import train_review_study

        return train_review_study(directory, **options(("epochs", "max_steps")))
    if stage == "benchmark-review50":
        from src.journal_review_study import benchmark_review_study

        return benchmark_review_study(study, directory)
    if stage == "review50-ui":
        from src.journal_scene_review import serve_scene_reviews

        return serve_scene_reviews(
            args.review_directory or directory / "journal_review50", args.port
        )
    if stage == "review50-report":
        from src.journal_scene_review import report_scene_reviews

        return report_scene_reviews(
            args.review_directory or directory / "journal_review50"
        )
    if stage == "revise-review50":
        from src.journal_review_revision import revise_review_study

        return revise_review_study(study, directory, **options(("output_directory",)))
    if stage == "prepare-escalation":
        from src.journal_escalation import prepare_escalation

        return prepare_escalation(directory)
    if stage == "train-escalation":
        from src.journal_escalation import train_escalation

        return train_escalation(directory, **options(("epochs", "max_steps")))
    if stage == "measure-escalation":
        from src.journal_escalation import measure_escalation

        return measure_escalation(directory, **options(("output_directory",)))
    if stage == "benchmark-escalation":
        from src.journal_escalation import benchmark_escalation

        return benchmark_escalation(
            study,
            directory,
            **options(("threshold", "output_directory", "measurement_path")),
        )
    if stage == "prepare-journal-quality":
        from src.journal_quality import prepare_journal_quality

        return prepare_journal_quality(
            directory, **options(("source_directory", "output_directory"))
        )
    if stage == "journal-quality-ui":
        from src.journal_quality_review import serve_quality_reviews

        return serve_quality_reviews(
            args.quality_directory or directory / "journal_quality", args.port
        )
    if stage == "calibrate-journal-quality":
        from src.journal_quality import calibrate_journal_quality

        return calibrate_journal_quality(
            args.quality_directory or directory / "journal_quality",
            **options(("output_directory",)),
        )
    if stage == "verify-journal-quality":
        from src.journal_quality_timing import verify_journal_quality

        return verify_journal_quality(
            study,
            args.quality_directory or directory / "journal_quality",
            **options(("selection_path", "output_directory", "repetitions")),
        )
    if stage == "activate-journal-quality":
        from src.journal_quality_timing import activate_journal_quality

        return activate_journal_quality(directory, profile_path=args.profile_path)
    if stage == "enable-journal-quality":
        from src.journal_quality_experimental import enable_experimental_quality

        return enable_experimental_quality(
            study,
            directory,
            experimental=args.experimental,
            **options(("output_directory",)),
        )
    if stage == "single-journal-profile":
        from src.journal_workflow import prepare_single_profile

        return prepare_single_profile(
            directory,
            **options(
                (
                    "model_directory",
                    "output_directory",
                    "detector_memory_format",
                    "deadline_seconds",
                )
            ),
        )
    if stage == "journal-benchmark":
        from src.journal_workflow import benchmark_journals

        return benchmark_journals(
            study,
            directory,
            **options(
                ("profile_path", "output_directory", "split", "max_frames", "policy")
            ),
        )
    raise ValueError(f"Unknown focused workflow stage {stage}.")
