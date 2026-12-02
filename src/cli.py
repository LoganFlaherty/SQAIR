from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import cv2

from src.dtld_adapter import (
    DatasetReadError,
    Observation,
    decode_observation,
    load_observations,
)

if TYPE_CHECKING:
    import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dtld_preview"
STATE_COLORS = {
    "red": (0, 0, 255),
    "yellow": (0, 255, 255),
    "red_yellow": (0, 165, 255),
    "green": (0, 255, 0),
    "off": (180, 180, 180),
    "unknown": (255, 255, 255),
}


def _nonnegative_integer(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Index must be an integer.") from exc
    if result < 0:
        raise argparse.ArgumentTypeError("Index must be zero or greater.")
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Preview DTLD frames and run the learned traffic journal pipeline.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    preview_parser = commands.add_parser(
        "preview", help="Save one camera frame and its annotations."
    )
    preview_parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Directory containing downloaded city folders and DTLD labels.",
    )
    preview_parser.add_argument(
        "--labels",
        type=Path,
        help="Explicit annotation JSON file. By default, discover labels for downloaded cities.",
    )
    preview_parser.add_argument("--city", help="Select frames from this city.")
    preview_parser.add_argument(
        "--index",
        type=_nonnegative_integer,
        default=0,
        help="Zero based index among available frames after filtering.",
    )
    preview_parser.add_argument(
        "--sequence",
        help="Select sequence identifiers containing this text, ignoring case.",
    )
    preview_parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the frame, annotation overlay and metadata JSON.",
    )
    preview_parser.set_defaults(handler=_preview)

    video = commands.add_parser(
        "caption-video", help="Caption selected footage observations on CPU."
    )
    video.add_argument("source", type=Path)
    video.add_argument(
        "--journal-pipeline",
        dest="journal_profile",
        type=Path,
        default=PROJECT_ROOT
        / "runs/traffic_training/journal_single/runtime/profile.json",
    )
    video.add_argument("--output-dir", type=Path, required=True)
    video.add_argument("--interval", type=float, default=2.0)
    video.set_defaults(handler=_caption_video)

    focus = commands.add_parser(
        "focus", help="Train and evaluate the focused traffic task."
    )
    focus.add_argument("--config", type=Path, default=PROJECT_ROOT / "study.json")
    focus.add_argument(
        "--source-run",
        dest="run_dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "caption_study",
    )
    focus.add_argument(
        "--directory", type=Path, default=PROJECT_ROOT / "runs" / "traffic_training"
    )
    focused_stages = focus.add_subparsers(dest="stage", required=True)
    focused_prepare = focused_stages.add_parser(
        "prepare", help="Partition sequences and export training signal crops."
    )
    focused_prepare.add_argument("--validation-fraction", type=float, default=0.25)
    focused_prepare.add_argument("--minimum-crop-size", type=int, default=3)
    color = focused_stages.add_parser(
        "train-color", help="Fit learned signal colors and validation support."
    )
    color.add_argument("--epochs", type=int, default=30)
    color.add_argument("--batch-size", type=int, default=64)
    color.add_argument("--seed", type=int, default=5037)
    color.add_argument("--output-dir", dest="output_directory", type=Path)
    color.add_argument("--data-dir", dest="data_directory", type=Path)
    focused_stages.add_parser(
        "prepare-color-crops",
        help="Add detector crop supervision and ambiguous predictions to color training.",
    )
    color_calibration = focused_stages.add_parser(
        "calibrate-color",
        help="Calibrate learned colors on validation crops from the selected detector.",
    )
    color_calibration.add_argument(
        "--color-dir", dest="color_directory", type=Path, required=True
    )
    color_calibration.add_argument(
        "--validation-dir", dest="validation_directory", type=Path, required=True
    )
    color_calibration.add_argument(
        "--output-dir", dest="output_directory", type=Path, required=True
    )
    teacher = focused_stages.add_parser(
        "prepare-detector",
        help="Cache signal targets and unverified vehicle teacher detections.",
    )
    teacher.add_argument("--teacher-threshold", type=float, default=0.7)
    teacher.add_argument("--max-train-frames", type=int)
    teacher.add_argument("--max-validation-frames", type=int)
    teacher.add_argument("--output-dir", dest="output_directory", type=Path)
    detector = focused_stages.add_parser(
        "train-detector",
        help="Adapt signal detection with vehicle replay and resumable checkpoints.",
    )
    detector.add_argument("--epochs", type=int, default=3)
    detector.add_argument("--max-steps", type=int)
    detector.add_argument("--output-dir", dest="output_directory", type=Path)
    focused_stages.add_parser(
        "select-detector",
        help="Select a validated detector while checking vehicle preservation.",
    )
    nearby = focused_stages.add_parser(
        "nearby-profile", help="Save configurable nearby geometry map thresholds."
    )
    nearby.add_argument(
        "--min-height", dest="minimum_height_fraction", type=float, default=0.075
    )
    nearby.add_argument(
        "--min-area", dest="minimum_area_fraction", type=float, default=0.002
    )
    nearby.add_argument(
        "--risk-height", dest="risk_height_fraction", type=float, default=0.20
    )
    nearby.add_argument(
        "--center-left", dest="center_left_fraction", type=float, default=0.40
    )
    nearby.add_argument(
        "--center-right", dest="center_right_fraction", type=float, default=0.60
    )
    nearby.add_argument(
        "--front-min-height",
        dest="minimum_front_height_fraction",
        type=float,
        default=0.12,
    )
    nearby.add_argument(
        "--front-min-bottom",
        dest="minimum_front_bottom_fraction",
        type=float,
        default=0.52,
    )
    nearby.add_argument(
        "--exclude-ego-vehicle", action=argparse.BooleanOptionalAction, default=True
    )
    journal_annotations = focused_stages.add_parser(
        "prepare-journals",
        help="Export vehicle and signal supervision for learned journals.",
    )
    journal_annotations.add_argument("--output-dir", dest="output_directory", type=Path)
    journal_data = focused_stages.add_parser(
        "prepare-journal-training",
        help="Pair images and filtered detections with separate journal targets.",
    )
    journal_data.add_argument("--output-dir", dest="output_directory", type=Path)
    single_features = focused_stages.add_parser(
        "prepare-single-features",
        help="Cache unannotated scene features for compact journal training.",
    )
    single_features.add_argument("--output-dir", dest="output_directory", type=Path)
    grounded_features = focused_stages.add_parser(
        "prepare-grounded-features",
        help="Align journal facts and cache original object image features.",
    )
    grounded_features.add_argument("--output-dir", dest="output_directory", type=Path)
    grounded_train = focused_stages.add_parser(
        "train-grounded-journal",
        help="Train the journal with explicit object fact supervision.",
    )
    grounded_train.add_argument("--epochs", type=int, default=6)
    grounded_train.add_argument("--batch-size", type=int, default=8)
    grounded_train.add_argument("--max-steps", type=int)
    grounded_train.add_argument("--output-dir", dest="output_directory", type=Path)
    grounded_evaluate = focused_stages.add_parser(
        "evaluate-grounded-journal",
        help="Measure generated object fact agreement on development sequences.",
    )
    grounded_evaluate.add_argument("--model-dir", dest="model_directory", type=Path)
    grounded_evaluate.add_argument("--output-dir", dest="output_directory", type=Path)
    grounded_report = focused_stages.add_parser(
        "grounded-accuracy-report",
        help="Compare vehicle facts and measure reference signal precision and recall.",
    )
    grounded_report.add_argument(
        "--journal", dest="journal_path", type=Path, required=True
    )
    grounded_report.add_argument(
        "--output-dir", dest="output_directory", type=Path, required=True
    )
    review50_prepare = focused_stages.add_parser(
        "prepare-review50",
        help="Reserve fifty unseen scenes and use remaining eligible frames for fitting.",
    )
    review50_prepare.add_argument("--review-count", type=int, default=50)
    review50_prepare.add_argument("--seed", type=int, default=5037)
    review50_train = focused_stages.add_parser(
        "train-review50",
        help="Fit the expanded model without using manual holdout observations.",
    )
    review50_train.add_argument("--epochs", type=int, default=4)
    review50_train.add_argument("--max-steps", type=int)
    focused_stages.add_parser(
        "benchmark-review50",
        help="Generate frozen journals for the reserved manual scenes.",
    )
    review50_ui = focused_stages.add_parser(
        "review50-ui",
        help="Check fifty complete scene journals with keyboard shortcuts.",
    )
    review50_ui.add_argument("--port", type=int, default=8770)
    review50_ui.add_argument("--review-dir", dest="review_directory", type=Path)
    review50_report = focused_stages.add_parser(
        "review50-report",
        help="Summarize saved human scene judgments without filling missing reviews.",
    )
    review50_report.add_argument("--review-dir", dest="review_directory", type=Path)
    review50_revision = focused_stages.add_parser(
        "revise-review50",
        help="Regenerate revised vehicle filtering and small signal recovery journals.",
    )
    review50_revision.add_argument("--output-dir", dest="output_directory", type=Path)
    focused_stages.add_parser(
        "prepare-escalation",
        help="Reserve development sequences for a larger journal expert.",
    )
    escalation_train = focused_stages.add_parser(
        "train-escalation", help="Train the larger Transformers journal expert."
    )
    escalation_train.add_argument("--epochs", type=int, default=4)
    escalation_train.add_argument("--max-steps", type=int)
    escalation_measure = focused_stages.add_parser(
        "measure-escalation",
        help="Measure both journal experts on separate development sequences.",
    )
    escalation_measure.add_argument("--output-dir", dest="output_directory", type=Path)
    escalation_benchmark = focused_stages.add_parser(
        "benchmark-escalation",
        help="Measure actual confidence based model escalation on the review scenes.",
    )
    escalation_benchmark.add_argument("--threshold", type=float, default=0.85)
    escalation_benchmark.add_argument(
        "--output-dir", dest="output_directory", type=Path
    )
    escalation_benchmark.add_argument(
        "--measurement", dest="measurement_path", type=Path
    )
    quality_prepare = focused_stages.add_parser(
        "prepare-journal-quality",
        help="Prepare quality calibration on the existing journal scenes.",
    )
    quality_prepare.add_argument("--source-dir", dest="source_directory", type=Path)
    quality_prepare.add_argument("--output-dir", dest="output_directory", type=Path)
    quality_ui = focused_stages.add_parser(
        "journal-quality-ui",
        help="Review caption usefulness for quality calibration.",
    )
    quality_ui.add_argument("--quality-dir", dest="quality_directory", type=Path)
    quality_ui.add_argument("--port", type=int, default=8774)
    quality_calibrate = focused_stages.add_parser(
        "calibrate-journal-quality",
        help="Select a quality gate using explicit development judgments.",
    )
    quality_calibrate.add_argument("--quality-dir", dest="quality_directory", type=Path)
    quality_calibrate.add_argument("--output-dir", dest="output_directory", type=Path)
    quality_verify = focused_stages.add_parser(
        "verify-journal-quality",
        help="Verify quality savings using fresh paired serial inference.",
    )
    quality_verify.add_argument("--quality-dir", dest="quality_directory", type=Path)
    quality_verify.add_argument("--selection", dest="selection_path", type=Path)
    quality_verify.add_argument("--output-dir", dest="output_directory", type=Path)
    quality_verify.add_argument("--repetitions", type=int, default=3)
    quality_activate = focused_stages.add_parser(
        "activate-journal-quality",
        help="Activate a reviewed quality decision after required timing checks.",
    )
    quality_activate.add_argument(
        "--profile", dest="profile_path", type=Path, required=True
    )
    quality_enable = focused_stages.add_parser(
        "enable-journal-quality",
        help="Enable automatic quality thresholds as an explicitly unreviewed experiment.",
    )
    quality_enable.add_argument("--experimental", action="store_true")
    quality_enable.add_argument("--output-dir", dest="output_directory", type=Path)
    single_profile = focused_stages.add_parser(
        "single-journal-profile",
        help="Configure one trained journal model and defer the larger model.",
    )
    single_profile.add_argument("--model-dir", dest="model_directory", type=Path)
    single_profile.add_argument(
        "--deadline", dest="deadline_seconds", type=float, default=1.0
    )
    single_profile.add_argument(
        "--detector-memory-format",
        choices=("contiguous", "channels_last"),
        default="channels_last",
    )
    single_profile.add_argument("--output-dir", dest="output_directory", type=Path)
    journal_benchmark = focused_stages.add_parser(
        "journal-benchmark",
        help="Measure shared multimodal journaling on development observations.",
    )
    journal_benchmark.add_argument(
        "--profile", dest="profile_path", type=Path, required=True
    )
    journal_benchmark.add_argument(
        "--output-dir", dest="output_directory", type=Path, required=True
    )
    journal_benchmark.add_argument(
        "--split", choices=("validation", "pilot"), default="validation"
    )
    journal_benchmark.add_argument("--max-frames", type=int)
    journal_benchmark.add_argument(
        "--policy",
        choices=("small_only", "large_only", "adaptive", "adaptive_without_quality"),
    )
    comparison = focused_stages.add_parser(
        "compare-policies",
        help="Compare all four frozen CPU policies and export figures.",
    )
    comparison.add_argument("--output-dir", dest="output_directory", type=Path)
    comparison.add_argument("--repetitions", type=int, default=4)
    focused_stages.add_parser(
        "export-experiment-data",
        help="Export the fifty experiment scenes and automatic caption checks.",
    )
    focused_stages.add_parser(
        "grade-captions",
        help="Grade frozen caption claims against dataset annotations.",
    )
    focus.set_defaults(handler=_focused)

    study = commands.add_parser(
        "study", help="Prepare source membership for journal training."
    )
    study.add_argument("--config", type=Path, default=PROJECT_ROOT / "study.json")
    study.add_argument(
        "--run-dir", type=Path, default=PROJECT_ROOT / "runs" / "caption_study"
    )
    stages = study.add_subparsers(dest="stage", required=True)
    init = stages.add_parser("init", help="Write a dataset configuration.")
    init.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    init.add_argument("--train-labels", type=Path)
    init.add_argument("--test-labels", type=Path)
    stages.add_parser("prepare", help="Prepare immutable dataset membership.")
    study.set_defaults(handler=_study)
    return parser


def _load(args: argparse.Namespace) -> list[Observation]:
    label_file = args.labels.expanduser().resolve() if args.labels is not None else None
    return load_observations(args.data_root.expanduser().resolve(), label_file)


def _select_observation(
    observations: list[Observation], args: argparse.Namespace
) -> Observation:
    selected = [item for item in observations if item.exists]
    if args.city is not None:
        selected = [item for item in selected if item.city == args.city]
    if args.sequence is not None:
        selected = [
            item
            for item in selected
            if args.sequence.casefold() in item.sequence_id.casefold()
        ]
    selected.sort(key=lambda item: item.relative_path)
    if not selected:
        raise DatasetReadError(
            "No locally available camera frames match the selected filters."
        )
    if args.index >= len(selected):
        raise DatasetReadError(
            f"Index {args.index} is outside the selected frames. "
            f"Choose an index from 0 to {len(selected) - 1}."
        )
    return selected[args.index]


def _annotation_overlay(frame: np.ndarray, labels: tuple[dict, ...]) -> np.ndarray:
    overlay = frame.copy()
    height, width = frame.shape[:2]
    for label in labels:
        try:
            x, y, box_width, box_height = (
                float(label[key]) for key in ("x", "y", "w", "h")
            )
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(value) for value in (x, y, box_width, box_height)):
            continue
        if box_width <= 0 or box_height <= 0:
            continue
        left, top = max(0, round(x)), max(0, round(y))
        right, bottom = (
            min(width - 1, round(x + box_width)),
            min(height - 1, round(y + box_height)),
        )
        if left > right or top > bottom:
            continue
        attributes = label.get("attributes", {})
        state = (
            str(attributes.get("state", "unknown"))
            if isinstance(attributes, dict)
            else "unknown"
        )
        color = STATE_COLORS.get(state, STATE_COLORS["unknown"])
        cv2.rectangle(overlay, (left, top), (right, bottom), color, 2)
        cv2.putText(
            overlay,
            state,
            (left, max(12, top - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )
    return overlay


def _save_image(path: Path, pixels: np.ndarray) -> None:
    if not cv2.imwrite(str(path), pixels):
        raise DatasetReadError(f"Could not save image to {path}.")


def _preview(args: argparse.Namespace) -> None:
    observation = _select_observation(_load(args), args)
    frame = decode_observation(observation)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{observation.city}_{args.index:05d}_{observation.observation_id[:10]}"
    frame_path = output_dir / f"{stem}_frame.png"
    labels_path = output_dir / f"{stem}_labels.png"
    metadata_path = output_dir / f"{stem}_metadata.json"
    height, width = frame.shape[:2]
    metadata = {
        "observation_id": observation.observation_id,
        "relative_path": observation.relative_path,
        "file_path": str(observation.file_path),
        "label_file": str(observation.label_file),
        "city": observation.city,
        "route": observation.route,
        "sequence_id": observation.sequence_id,
        "timestamp_raw": observation.timestamp_raw,
        "width": width,
        "height": height,
        "channels": frame.shape[2],
        "labels": observation.labels,
        "frame_path": str(frame_path),
        "labels_path": str(labels_path),
    }
    _save_image(frame_path, frame)
    _save_image(labels_path, _annotation_overlay(frame, observation.labels))
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Source frame: {observation.relative_path}")
    print(f"Sequence: {observation.sequence_id}")
    print(f"Source timestamp: {observation.timestamp_raw}")
    print(f"Full frame dimensions: {width} by {height}")
    print(f"Traffic light annotations: {len(observation.labels)}")
    print(f"Unannotated frame: {frame_path}")
    print(f"Annotation preview: {labels_path}")
    print(f"Metadata: {metadata_path}")


def _caption_video(args: argparse.Namespace) -> None:
    from src.video import caption_video

    summary = caption_video(
        args.source.expanduser().resolve(),
        args.output_dir.expanduser().resolve(),
        interval_s=args.interval,
        journal_profile=args.journal_profile.expanduser().resolve(),
    )
    print(json.dumps(summary, indent=2))


def _focused(args: argparse.Namespace) -> None:
    from src.focused_workflow import run_focused

    result = run_focused(args)
    summary = {
        key: result[key]
        for key in (
            "frame_counts",
            "sequence_counts",
            "crop_counts",
            "selection",
            "calibration",
            "latency",
            "lights",
            "progress",
            "observations",
            "candidate_captions",
            "deadline_misses",
            "deadline_seconds",
            "escalations",
            "completed_steps",
        )
        if key in result
    }
    if args.stage.endswith("journal-quality"):
        summary = {
            key: result[key]
            for key in (
                "status",
                "reason",
                "observations",
                "review",
                "gate_enabled",
                "ready_for_activation",
                "gate_qualified",
                "profile",
                "mean_baseline_ms",
                "mean_quality_ms",
                "useful_caption_loss",
                "gate_abstentions",
                "factual_validation",
                "summary",
                "active_gate_mode",
            )
            if key in result
        }
    if summary:
        print(json.dumps(summary, indent=2))
    output = args.directory
    if args.stage == "compare-policies":
        output = args.output_directory or args.directory.parent / "policy_comparison"
    elif args.stage in {"export-experiment-data", "grade-captions"}:
        output = Path(result["output_directory"])
    print(output.expanduser().resolve())


def _study(args: argparse.Namespace) -> None:
    from src.workflow import Study, init_config

    config = args.config.expanduser().resolve()
    if args.stage == "init":
        data = args.data_root.expanduser().resolve()
        labels = data / "DTLD_Labels_v2.0" / "v2.0"
        init_config(
            config,
            data,
            train_labels=args.train_labels or labels / "DTLD_train.json",
            test_labels=args.test_labels or labels / "DTLD_test.json",
        )
        print(config)
        return
    study = Study(config, args.run_dir.expanduser())
    study.prepare()
    print(study.directory)


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, TypeError, ValueError, RuntimeError, cv2.error) as exc:
        parser.error(str(exc))
    return 0
