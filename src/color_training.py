"""Fit a compact signal classifier using native Transformers image features."""

from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.captioner import _from_pretrained, _without_advisories
from src.evaluate import read_jsonl
from src.experiment import read_json, write_json
from src.specialist import SupportCalibration

MODEL_ID = "google/mobilenet_v2_1.0_224"
REVISION = "75e607b00aeae1297cc89d026a118bce012f5c5a"
STATES = ("red", "yellow", "green", "red_yellow", "off", "unknown")
FEATURE_VERSION = "mobilenet64_and_spatial_hsv_v1"


def prepare_detector_crops(
    study, directory: Path, teacher_directory: Path, output: Path
) -> dict:
    from collections import Counter

    from src.dtld_adapter import decode_observation
    from src.experiment import write_jsonl
    from src.study_data import pixel_hash, preprocess_frame
    from src.traffic import TrafficSettings, interpret_detections
    from src.traffic_evaluate import evaluate_lights

    original, preparation = _load_rows(directory)
    teacher = read_json(teacher_directory / "teacher_metadata.json")
    if (
        teacher["manifest"] != preparation["manifest"]
        or teacher["targets"] != _digest(teacher_directory / "teacher_targets.jsonl")
        or teacher["limited_subset"]
    ):
        raise ValueError(
            "Detector crop preparation requires the complete unchanged teacher cache."
        )
    if output.exists():
        raise ValueError("Use a new directory for detector crop training inputs.")
    output.mkdir(parents=True)
    rows, seen = [], {}
    for row in original:
        if row["split"] != "train":
            continue
        source = (directory / row["crop_path"]).resolve()
        if (
            not source.is_relative_to(directory.resolve())
            or _digest(source) != row["crop_file_sha256"]
        ):
            raise ValueError("An original training crop changed before augmentation.")
        target = output / row["crop_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        rows.append({**row, "state_origin": "reference_crop"})
        seen[row["crop_pixel_hash"]] = "train"
    observations = study._inventory()
    cached = read_jsonl(teacher_directory / "teacher_targets.jsonl")
    for index, record in enumerate(cached):
        if record["split"] not in {"train", "validation"}:
            raise ValueError(
                "Detector color crops must exclude pilot and test observations."
            )
        observation = observations[record["observation_id"]]
        bgr = decode_observation(observation)
        rgb = preprocess_frame(bgr, (bgr.shape[1], bgr.shape[0]))
        if pixel_hash(rgb) != record["input_pixel_hash"]:
            raise ValueError(
                "A detector crop source changed after teacher preparation."
            )
        lights = interpret_detections(
            rgb, record["teacher_predictions"], TrafficSettings()
        )["traffic_lights"]
        matches = {
            pair["prediction_index"]: pair["reference_index"]
            for pair in evaluate_lights(lights, tuple(record["reference_signals"]))[
                "pairs"
            ]
        }
        for number, light in enumerate(lights):
            x1, y1, x2, y2 = light["box"]
            box = [
                int(np.floor(x1)),
                int(np.floor(y1)),
                int(np.ceil(x2)),
                int(np.ceil(y2)),
            ]
            crop = rgb[box[1] : box[3], box[0] : box[2]]
            if min(crop.shape[:2]) < 3:
                continue
            digest = pixel_hash(crop)
            if digest in seen and seen[digest] != record["split"]:
                continue
            seen[digest] = record["split"]
            matched = matches.get(number)
            label = record["reference_signals"][matched] if matched is not None else {}
            state = label.get("attributes", {}).get("state", "unknown")
            if state not in STATES:
                state = "unknown"
            identity = hashlib.sha256(
                f"{observation.observation_id}\0{number}\0{digest}".encode()
            ).hexdigest()
            relative = Path("detected_crops") / record["split"] / f"{identity}.png"
            path = output / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop).save(path)
            rows.append(
                {
                    "crop_id": identity,
                    "crop_path": relative.as_posix(),
                    "state": state,
                    "split": record["split"],
                    "observation_id": observation.observation_id,
                    "sequence_id": observation.sequence_id,
                    "crop_file_sha256": _digest(path),
                    "crop_pixel_hash": digest,
                    "input_pixel_hash": record["input_pixel_hash"],
                    "box": box,
                    "track_id": label.get("track_id"),
                    "teacher_score": light["score"],
                    "teacher_reference_index": matched,
                    "state_origin": "matched_detector_crop"
                    if matched is not None
                    else "unverified_unmatched_prediction",
                }
            )
        if (index + 1) % 25 == 0 or index + 1 == len(cached):
            print(f"Detector color crops {index + 1}/{len(cached)}", flush=True)
    if not any(row["split"] == "validation" for row in rows):
        raise ValueError(
            "Detected signal crops are required for validation calibration."
        )
    shutil.copyfile(directory / "manifest.jsonl", output / "manifest.jsonl")
    write_jsonl(output / "crops.jsonl", rows)
    result = {
        **preparation,
        "crop_manifest": _digest(output / "crops.jsonl"),
        "original_crop_manifest": preparation["crop_manifest"],
        "teacher_targets": teacher["targets"],
        "crop_counts": {
            split: dict(Counter(row["state"] for row in rows if row["split"] == split))
            for split in ("train", "validation")
        },
        "meaning": "Training combines reference signal crops with actual detector crops. Validation uses detector crops only. Matched boxes inherit DTLD states. Unmatched teacher boxes receive an explicitly unverified unknown target, not a manually established negative label. Original sequence partitions remain unchanged. Pilot and test pixels are not decoded.",
    }
    write_json(output / "preparation.json", result)
    return result


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spatial_color_features(rgb: np.ndarray) -> np.ndarray:
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.dtype != np.uint8
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or min(rgb.shape[:2]) < 1
    ):
        raise ValueError("Color features require a nonempty uint8 RGB crop.")
    resized = cv2.resize(rgb, (16, 32), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV).astype(np.float32)
    values = []
    for section in (hsv, *np.array_split(hsv, 3, axis=0)):
        hue, saturation, brightness = section.reshape(-1, 3).T
        saturation, brightness = saturation / 255, brightness / 255
        for weights in (
            saturation,
            saturation * brightness,
            saturation * brightness**2,
        ):
            histogram, _ = np.histogram(hue, bins=18, range=(0, 180), weights=weights)
            values.extend(histogram / len(hue))
        for channel in (saturation, brightness):
            values.extend(np.percentile(channel, (10, 50, 90, 98), method="linear"))
    return np.asarray(values, dtype=np.float32)


class ColorFeatureExtractor:
    def __init__(self):
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        with _without_advisories(
            "torch.distributed.elastic.multiprocessing.redirects",
            ("NOTE: Redirects are currently not supported in Windows or MacOs.",),
        ):
            import torch
            from transformers import AutoModel
        self.torch = torch
        torch.set_num_threads(6)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        self.model = _from_pretrained(
            AutoModel.from_pretrained,
            MODEL_ID,
            {
                "revision": REVISION,
                "cache_dir": "models/huggingface/hub",
                "local_files_only": False,
                "trust_remote_code": False,
            },
            dtype=torch.float32,
        ).eval()
        self.model.requires_grad_(False)

    def extract(self, images: list[np.ndarray]) -> np.ndarray:
        if not images:
            raise ValueError("Provide at least one signal crop.")
        pixels = np.stack(
            [
                np.asarray(
                    Image.fromarray(image).resize((64, 64), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                ).transpose(2, 0, 1)
                / 127.5
                - 1
                for image in images
            ]
        )
        with self.torch.inference_mode():
            features = self.model(
                pixel_values=self.torch.from_numpy(pixels)
            ).pooler_output.numpy()
        return np.concatenate(
            [features, np.stack([spatial_color_features(image) for image in images])],
            axis=1,
        ).astype(np.float32)


def _load_rows(directory: Path) -> tuple[list[dict], dict]:
    preparation = read_json(directory / "preparation.json")
    if preparation["crop_manifest"] != _digest(
        directory / "crops.jsonl"
    ) or preparation["manifest"] != _digest(directory / "manifest.jsonl"):
        raise ValueError("Focused training inputs changed after preparation.")
    rows = read_jsonl(directory / "crops.jsonl")
    if any(
        row["split"] not in {"train", "validation"} or row["state"] not in STATES
        for row in rows
    ):
        raise ValueError(
            "Color training accepts only prepared training and validation crops."
        )
    sequences = {
        split: {row["sequence_id"] for row in rows if row["split"] == split}
        for split in ("train", "validation")
    }
    if not all(sequences.values()) or sequences["train"] & sequences["validation"]:
        raise ValueError(
            "Color training and validation sequences must be nonempty and disjoint."
        )
    return rows, preparation


def _features(
    directory: Path,
    rows: list[dict],
    output: Path,
    extractor: ColorFeatureExtractor,
    batch_size: int,
) -> tuple[np.ndarray, list[dict]]:
    cache = output / "features.npz"
    signature = _digest(directory / "crops.jsonl")
    if cache.exists():
        with np.load(cache, allow_pickle=False) as stored:
            if (
                str(stored["signature"]) != signature
                or str(stored["version"]) != FEATURE_VERSION
            ):
                raise ValueError("The color feature cache belongs to different inputs.")
            return stored["features"], rows
    batches, images = [], []
    for index, row in enumerate(rows):
        path = (directory / row["crop_path"]).resolve()
        if (
            not path.is_relative_to(directory.resolve())
            or _digest(path) != row["crop_file_sha256"]
        ):
            raise ValueError("A signal crop changed or leaves the prepared directory.")
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("RGB")))
        if len(images) == batch_size or index + 1 == len(rows):
            batches.append(extractor.extract(images))
            images = []
            print(f"Color features {index + 1}/{len(rows)}", flush=True)
    features = np.concatenate(batches)
    np.savez_compressed(
        cache, features=features, signature=signature, version=FEATURE_VERSION
    )
    return features, rows


def _confusion(labels: np.ndarray, predictions: np.ndarray) -> list[list[int]]:
    result = np.zeros((len(STATES), len(STATES)), dtype=np.int64)
    np.add.at(result, (labels, predictions), 1)
    return result.tolist()


def _balanced_accuracy(labels: np.ndarray, predictions: np.ndarray) -> float:
    return float(
        np.mean(
            [
                np.mean(predictions[labels == label] == label)
                for label in np.unique(labels)
            ]
        )
    )


def _class_calibrations(labels, predicted, confidence, eligible):
    calibrations, acceptance = {}, {}
    for index, state in enumerate(STATES):
        selected = eligible & (predicted == index)
        if state == "unknown" or selected.sum() < 5:
            continue
        scores, correct = confidence[selected], labels[selected] == index
        calibrations[state] = asdict(
            SupportCalibration.fit(scores.tolist(), correct.tolist())
        )
        for threshold in sorted(set(scores.tolist())):
            accepted = scores >= threshold
            if accepted.sum() >= 5 and correct[accepted].mean() >= 0.9:
                acceptance[state] = {
                    "threshold": threshold,
                    "support_rate": float(correct[accepted].mean()),
                    "count": int(accepted.sum()),
                }
                break
    return calibrations, acceptance


def train_color_classifier(
    directory: Path,
    output: Path,
    *,
    epochs: int = 30,
    batch_size: int = 64,
    seed: int = 5037,
) -> dict:
    if epochs < 1 or batch_size < 1:
        raise ValueError("Training epochs and batch size must be positive.")
    if (output / "metadata.json").exists():
        raise ValueError("Use a new output directory for another color training run.")
    rows, preparation = _load_rows(directory)
    output.mkdir(parents=True, exist_ok=True)
    extractor = ColorFeatureExtractor()
    torch = extractor.torch
    torch.manual_seed(seed)
    features, rows = _features(directory, rows, output, extractor, batch_size)
    train = np.array([row["split"] == "train" for row in rows])
    validation_sequences = sorted(
        {row["sequence_id"] for row in rows if row["split"] == "validation"}
    )
    if len(validation_sequences) < 2:
        raise ValueError(
            "Separate sequence groups are required for model selection and support calibration."
        )
    selection_sequences = set(validation_sequences[::2])
    selection = np.array(
        [
            row["split"] == "validation" and row["sequence_id"] in selection_sequences
            for row in rows
        ]
    )
    calibration = ~train & ~selection
    labels = np.array([STATES.index(row["state"]) for row in rows])
    mean, scale = features[train].mean(axis=0), features[train].std(axis=0).clip(0.05)
    normalized = ((features - mean) / scale).clip(-10, 10)
    x = torch.from_numpy(normalized)
    y = torch.from_numpy(labels).long()
    model = torch.nn.Linear(features.shape[1], len(STATES))
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    counts = np.bincount(labels[train], minlength=len(STATES))
    class_weights = torch.from_numpy((1 / np.sqrt(counts.clip(1))).astype(np.float32))
    loss_function = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    training_indices = np.flatnonzero(train)
    best_score, best, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(training_indices)
        losses = []
        for start in range(0, len(order), batch_size):
            chosen = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(x[chosen]), y[chosen])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.inference_mode():
            predictions = model(x[selection]).argmax(dim=1).numpy()
        score = _balanced_accuracy(labels[selection], predictions)
        history.append(
            {
                "epoch": epoch,
                "training_loss": float(np.mean(losses)),
                "selection_balanced_accuracy": score,
            }
        )
        print(
            f"Color epoch {epoch}/{epochs} selection balanced accuracy {score:.3f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
    model.load_state_dict(best)
    with torch.inference_mode():
        probabilities = model(x).softmax(dim=1).numpy()
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    calibrations, acceptance = _class_calibrations(
        labels, predicted, confidence, calibration
    )
    np.savez_compressed(
        output / "head.npz",
        weight=best["weight"].numpy(),
        bias=best["bias"].numpy(),
        mean=mean,
        scale=scale,
    )
    metadata = {
        "schema": 2,
        "model_id": MODEL_ID,
        "revision": REVISION,
        "feature_version": FEATURE_VERSION,
        "head_sha256": _digest(output / "head.npz"),
        "crop_manifest": preparation["crop_manifest"],
        "focused_manifest": preparation["manifest"],
        "states": list(STATES),
        "input_size": [64, 64],
        "minimum_support": 0.9,
        "calibrations": calibrations,
        "acceptance": acceptance,
        "minimum_calibration_samples": 5,
        "selection_sequences": sorted(selection_sequences),
        "calibration_sequences": sorted(
            set(validation_sequences) - selection_sequences
        ),
        "train_counts": dict(zip(STATES, counts.tolist(), strict=True)),
        "history": history,
        "selection": {
            "count": int(selection.sum()),
            "balanced_accuracy": best_score,
            "confusion": _confusion(labels[selection], predicted[selection]),
        },
        "calibration": {
            "count": int(calibration.sum()),
            "balanced_accuracy": _balanced_accuracy(
                labels[calibration], predicted[calibration]
            ),
            "confusion": _confusion(labels[calibration], predicted[calibration]),
        },
        "meaning": "Frozen pretrained MobileNet features and spatial color features feed a supervised linear head. Model selection and empirical class support calibration use separate validation sequences. Test and pilot data are excluded. The calibration is empirical and does not guarantee correctness on detected crops.",
    }
    write_json(output / "metadata.json", metadata)
    return metadata


def calibrate_detector_colors(
    model_directory: Path, validation_directory: Path, output_directory: Path
) -> dict:
    metadata = read_json(model_directory / "metadata.json")
    validation = read_json(validation_directory / "metadata.json")
    if output_directory.exists():
        raise ValueError("Use a new directory for detector specific color calibration.")
    expected = validation.get("model", {}).get("learned_color") or {}
    if (
        metadata.get("schema") != 2
        or metadata["head_sha256"] != _digest(model_directory / "head.npz")
        or expected.get("metadata_sha256") != _digest(model_directory / "metadata.json")
        or expected.get("head_sha256") != metadata["head_sha256"]
    ):
        raise ValueError("The validation run must use this exact learned color model.")
    if (
        validation["split"] != "validation"
        or validation["manifest"] != metadata["focused_manifest"]
        or validation["journal"] != _digest(validation_directory / "journal.jsonl")
        or validation["light_evaluation"]
        != _digest(validation_directory / "light_evaluation.jsonl")
    ):
        raise ValueError(
            "Detector color calibration needs unchanged validation inputs and outputs."
        )
    evaluations = {
        row["observation_id"]: row
        for row in read_jsonl(validation_directory / "light_evaluation.jsonl")
    }
    labels, predictions, scores, observed_sequences = [], [], [], set()
    for row in read_jsonl(validation_directory / "journal.jsonl"):
        if (
            row["repetition"] != 1
            or row["sequence_id"] not in metadata["calibration_sequences"]
            or row.get("small") is None
        ):
            continue
        if row["split"] != "validation":
            raise ValueError(
                "Only validation observations may calibrate detector colors."
            )
        observed_sequences.add(row["sequence_id"])
        pairs = {
            pair["prediction_index"]: pair
            for pair in evaluations[row["observation_id"]]["pairs"]
        }
        for index, light in enumerate(
            row["small"]["structured_output"]["traffic_lights"]
        ):
            evidence = light["color_evidence"]
            prediction, score = evidence["predicted_state"], evidence["raw_score"]
            if (
                prediction not in STATES
                or isinstance(score, bool)
                or not 0 <= score <= 1
            ):
                raise ValueError(
                    "Learned color predictions must use known states and finite scores."
                )
            reference = pairs.get(index, {}).get("reference_color", "unknown")
            labels.append(STATES.index(reference))
            predictions.append(STATES.index(prediction))
            scores.append(score)
    if len(scores) < 10 or len(observed_sequences) < 2:
        raise ValueError(
            "Detected color calibration needs ten crops from at least two calibration sequences."
        )
    calibrations, acceptance = _class_calibrations(
        np.asarray(labels),
        np.asarray(predictions),
        np.asarray(scores),
        np.ones(len(scores), dtype=bool),
    )
    output_directory.mkdir(parents=True)
    shutil.copyfile(model_directory / "head.npz", output_directory / "head.npz")
    result = {
        **metadata,
        "training_calibration": metadata["calibration"],
        "calibration": {
            "count": len(scores),
            "balanced_accuracy": _balanced_accuracy(
                np.asarray(labels), np.asarray(predictions)
            ),
            "confusion": _confusion(np.asarray(labels), np.asarray(predictions)),
        },
        "calibrations": calibrations,
        "acceptance": acceptance,
        "detector_profile_hash": validation["detector_profile_hash"],
        "detector_calibration": {
            "validation_journal": validation["journal"],
            "validation_evaluation": validation["light_evaluation"],
            "crops": len(scores),
            "sequences": sorted(observed_sequences),
            "meaning": "Only the original color calibration sequences are used. Matched predictions use DTLD states and unmatched predictions are treated as unverifiable unknown targets. Model selection sequences and test data are excluded.",
        },
    }
    write_json(output_directory / "metadata.json", result)
    return result


@dataclass(frozen=True)
class LearnedColor:
    color: str
    predicted_state: str
    raw_score: float
    support_probability: float | None
    reason: str


class LearnedColorClassifier:
    def __init__(self, directory: Path):
        metadata = read_json(directory / "metadata.json")
        if (
            metadata.get("schema") != 2
            or metadata.get("feature_version") != FEATURE_VERSION
            or metadata.get("model_id") != MODEL_ID
            or metadata.get("revision") != REVISION
            or metadata.get("states") != list(STATES)
            or metadata.get("head_sha256") != _digest(directory / "head.npz")
        ):
            raise ValueError(
                "The learned color classifier has incompatible or changed artifacts."
            )
        with np.load(directory / "head.npz", allow_pickle=False) as head:
            self.weight, self.bias, self.mean, self.scale = (
                head[name] for name in ("weight", "bias", "mean", "scale")
            )
        if (
            self.weight.shape != (len(STATES), len(self.mean))
            or self.bias.shape != (len(STATES),)
            or self.scale.shape != self.mean.shape
            or any(
                not np.isfinite(value).all()
                for value in (self.weight, self.bias, self.mean, self.scale)
            )
            or np.any(self.scale <= 0)
        ):
            raise ValueError("The learned color head has invalid numerical parameters.")
        self.extractor = ColorFeatureExtractor()
        self.profile = {
            "metadata_sha256": _digest(directory / "metadata.json"),
            "head_sha256": metadata["head_sha256"],
            "feature_version": FEATURE_VERSION,
            "detector_profile_hash": metadata.get("detector_profile_hash"),
        }
        self.minimum_support = metadata["minimum_support"]
        if (
            type(self.minimum_support) not in (int, float)
            or not 0 <= self.minimum_support <= 1
        ):
            raise ValueError(
                "The color acceptance probability must be a finite fraction."
            )
        self.acceptance = metadata["acceptance"]
        for state, threshold in self.acceptance.items():
            if (
                state not in STATES
                or state == "unknown"
                or type(threshold["count"]) is not int
                or threshold["count"] < 5
                or not 0 <= threshold["threshold"] <= 1
                or not self.minimum_support <= threshold["support_rate"] <= 1
            ):
                raise ValueError(
                    "Color acceptance requires sufficient validated support."
                )
        self.calibrations = {
            state: SupportCalibration(
                tuple(value["upper_bounds"]),
                tuple(value["support_rates"]),
                value["sample_count"],
            )
            for state, value in metadata["calibrations"].items()
        }

    def predict_crops(self, images: list[np.ndarray]) -> list[LearnedColor]:
        if not images:
            return []
        features = ((self.extractor.extract(images) - self.mean) / self.scale).clip(
            -10, 10
        )
        logits = features @ self.weight.T + self.bias
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        results = []
        for image, scores in zip(images, probabilities, strict=True):
            state, score = STATES[int(scores.argmax())], float(scores.max())
            calibration = self.calibrations.get(state)
            support = calibration.predict(score) if calibration is not None else None
            accepted = self.acceptance.get(state)
            resolved = (
                state != "unknown"
                and min(image.shape[:2]) >= 3
                and support is not None
                and support >= self.minimum_support
                and accepted is not None
                and score >= accepted["threshold"]
            )
            results.append(
                LearnedColor(
                    state if resolved else "unknown",
                    state,
                    score,
                    support,
                    "Calibrated color accepted."
                    if resolved
                    else "Color support is insufficient or unavailable.",
                )
            )
        return results
