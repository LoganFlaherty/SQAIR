"""Compare frozen journal policies using fresh serial CPU observations."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from src.evaluate import read_jsonl
from src.experiment import (
    ADAPTIVE,
    POLICIES,
    UNCERTAINTY_ONLY,
    read_json,
    runtime_metadata,
    write_json,
    write_jsonl,
)
from src.journal_export import selected_structure
from src.journal_grounded_training import _light_totals
from src.journal_quality import load_quality_package, reviewed_quality_rows
from src.journal_single_training import _digest
from src.journal_workflow import benchmark_observations
from src.study_data import pixel_hash
from src.traffic_evaluate import evaluate_lights, sanitize_reference_signals

LABELS = {
    "small_only": "Small only",
    "large_only": "Large only",
    ADAPTIVE: "Adaptive with quality",
    UNCERTAINTY_ONLY: "Adaptive without quality",
}
PROTOCOL = "counterbalanced_frozen_policy_comparison_v1"


def policy_orders(repetitions=4):
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("Choose a positive number of timing repetitions.")
    return [
        tuple(POLICIES[(repeat + offset) % len(POLICIES)] for offset in (0, 1, 3, 2))
        for repeat in range(repetitions)
    ]


def published_lights(record):
    if not record.get("final_caption") or record.get("deadline_missed"):
        return []
    structured = selected_structure(record)
    colors = {
        row["id"]: row["color"]
        for row in (structured.get("journal_facts") or {}).get("lights", [])
        if row["color"] != "unknown"
    }
    return [
        {"box": row["box"], "color": colors[row["id"]], "score": row["score"]}
        for row in structured.get("objects", [])
        if row["kind"] == "light" and row["id"] in colors
    ]


def summarize_policy(records, references):
    if not records:
        raise ValueError("Policy summaries require measured observations.")
    elapsed = np.asarray([row["timings_ns"]["total"] / 1e6 for row in records])
    evaluations = []
    for row in records:
        predictions = published_lights(row)
        labels, _ = sanitize_reference_signals(
            references[row["observation_id"]], tuple(row["input_size"])
        )
        evaluation = evaluate_lights(predictions, tuple(labels))
        evaluation["colored_predictions"] = len(predictions)
        evaluations.append(evaluation)
    counts = Counter(row["status"] for row in records)
    attempts = len(records)
    return {
        "attempts": attempts,
        "unique_observations": len({row["observation_id"] for row in records}),
        "candidate_captions": counts["candidate"],
        "candidate_coverage": counts["candidate"] / attempts,
        "deadline_misses": sum(row["deadline_missed"] for row in records),
        "deadline_miss_rate": sum(row["deadline_missed"] for row in records) / attempts,
        "quality_abstentions": sum(
            "severely_degraded" in row["route_reasons"] for row in records
        ),
        "quality_abstention_rate": sum(
            "severely_degraded" in row["route_reasons"] for row in records
        )
        / attempts,
        "large_calls": sum(row.get("large") is not None for row in records),
        "large_call_rate": sum(row.get("large") is not None for row in records)
        / attempts,
        "escalations": sum("escalated" in row["route_reasons"] for row in records),
        "budget_fallbacks": sum(
            "small_fallback" in row["route_reasons"] for row in records
        ),
        "statuses": dict(counts),
        "latency": {
            "mean_ms": float(elapsed.mean()),
            "median_ms": float(np.median(elapsed)),
            "p95_ms": float(np.percentile(elapsed, 95)),
            "maximum_ms": float(elapsed.max()),
        },
        "traffic_lights": _light_totals(evaluations),
    }


def _share_frames(directory, shared, membership):
    directory, shared = directory.resolve(), shared.resolve()
    if directory.parent != shared.parent or directory == shared:
        raise ValueError("Comparison frames must remain beside their measured runs.")
    records = read_jsonl(directory / "journal.jsonl")
    shared.mkdir(exist_ok=True)
    for row in records:
        source = (directory / row["frame_path"]).resolve()
        target = shared / f"{row['observation_id']}.png"
        if not source.is_relative_to(directory) or not target.is_relative_to(shared):
            raise ValueError("A comparison frame path left its experiment directory.")
        pixels = cv2.imdecode(np.frombuffer(source.read_bytes(), np.uint8), 1)
        if (
            pixels is None
            or pixel_hash(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
            != membership[row["observation_id"]]
        ):
            raise ValueError(
                "A saved comparison frame differs from the frozen observation."
            )
        if target.exists():
            if _digest(source) != _digest(target):
                raise ValueError(
                    "A repeated policy received different original frame pixels."
                )
            source.unlink()
        else:
            source.replace(target)
        row["frame_path"] = f"../frames/{target.name}"
    (directory / "frames").rmdir()
    write_jsonl(directory / "journal.jsonl", records)
    for name in ("journal.html", "journal.txt"):
        (directory / name).unlink(missing_ok=True)
    return records


def _human_review_summary(scenes, reviews, records):
    by_id = {row["observation_id"]: row for row in scenes}
    judgments = {row["observation_id"]: row for row in reviews}
    matched = useful = 0
    for row in records:
        identity = row["observation_id"]
        verdict = judgments[identity]["caption_outcome"]
        if verdict is not None and row["final_caption"] == by_id[identity]["caption"]:
            matched += 1
            useful += verdict == "useful"
    return {
        "reviewed_matching_attempts": matched,
        "useful_matching_attempts": useful,
        "factual_accuracy": None,
        "meaning": "Human answers apply only to unchanged complete captions. Vehicle factual accuracy is not established by automatic geometry annotations.",
    }


def render_results(directory):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = read_json(directory / "report.json")
    summaries = report["policies"]
    assessment_path = directory / "deadline_assessment.json"
    assessment = read_json(assessment_path) if assessment_path.is_file() else None
    if assessment and assessment["source_report_sha256"] != _digest(
        directory / "report.json"
    ):
        raise ValueError("The deadline assessment refers to different saved results.")
    target_seconds = (
        assessment["target_deadline_ns"] / 1e9
        if assessment
        else report["deadline_seconds"]
    )
    colors = ["#4775a7", "#8159a5", "#259789", "#d3953d"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    policies = list(POLICIES)
    headers = [
        "Policy",
        "Mean\nms",
        "P95\nms",
        "Maximum\nms",
        "Published\n%",
        "Large use\n%",
        "Quality\nabstain %",
        "Late\n%",
        "Signal\nprecision %",
        "Signal\nrecall %",
    ]
    cells = []
    for policy in policies:
        values = summaries[policy]
        signal = values["traffic_lights"]
        percentage = lambda value: (
            f"{100 * value:.1f}" if value is not None else "Unavailable"
        )
        cells.append(
            [
                LABELS[policy],
                *[
                    f"{values['latency'][name]:.1f}"
                    for name in ("mean_ms", "p95_ms", "maximum_ms")
                ],
                *[
                    percentage(values[name])
                    for name in (
                        "candidate_coverage",
                        "large_call_rate",
                        "quality_abstention_rate",
                        "deadline_miss_rate",
                    )
                ],
                percentage(signal["reported_color_precision"]),
                percentage(signal["correct_color_recall"]),
            ]
        )
    figure, axis = plt.subplots(figsize=(13.5, 4.3))
    axis.axis("off")
    table = axis.table(
        cellText=cells,
        colLabels=headers,
        cellLoc="center",
        colWidths=[0.225] + [0.086] * 9,
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.35)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#e1e6ed")
        if row == 0:
            cell.set_facecolor("#23364d")
            cell.set_text_props(color="white", weight="bold")
            cell.set_height(cell.get_height() * 1.35)
            cell.get_text().set_fontsize(10.5)
        else:
            cell.set_facecolor("#f1f4f8" if row % 2 else "white")
            if column == 0:
                cell.set_text_props(ha="left", color=colors[row - 1], weight="bold")
    figure.suptitle(
        "Traffic journal policy comparison",
        x=0.04,
        ha="left",
        fontsize=18,
        weight="bold",
    )
    figure.text(
        0.04,
        0.86,
        f"{report['observations']} scenes, {report['repetitions']} repetitions, {report['attempts_per_policy']} attempts per policy. "
        + (
            f"Recorded setting {report['deadline_seconds']:.1f} s. New limit {target_seconds:.1f} s, assessed from saved timing."
            if assessment
            else f"CPU deadline {target_seconds:.1f} seconds."
        ),
        fontsize=10,
    )
    figure.text(
        0.04,
        0.06,
        "Signal precision and recall use DTLD reference colors. Published entries are candidates. Human vehicle accuracy remains unverified.",
        fontsize=10,
        color="#526174",
    )
    figure.subplots_adjust(left=0.035, right=0.97, top=0.81, bottom=0.13)
    figure.savefig(directory / "policy_table.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(14, 9))
    x = np.arange(len(policies))
    names = [
        "Small\nonly",
        "Large\nonly",
        "Adaptive\nwith quality",
        "Adaptive\nwithout quality",
    ]
    samples = []
    for policy in policies:
        samples.append(
            [
                row["timings_ns"]["total"] / 1e6
                for item in report["runs"]
                if item["policy"] == policy
                for row in read_jsonl(directory / item["directory"] / "journal.jsonl")
            ]
        )
    boxes = axes[0, 0].boxplot(
        samples, positions=x, widths=0.55, patch_artist=True, showfliers=True
    )
    for patch, color in zip(boxes["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[0, 0].axhline(
        target_seconds * 1000,
        color="#b84444",
        linestyle="--",
        label="New limit, saved timing" if assessment else "Deadline",
    )
    axes[0, 0].set(
        title="Observation latency", ylabel="Milliseconds", xticks=x, xticklabels=names
    )
    axes[0, 0].legend(frameon=False)

    for axis, fields, title in [
        (
            axes[0, 1],
            [
                ("candidate_coverage", "Published"),
                ("large_call_rate", "Large model used"),
            ],
            "Publication and model use",
        ),
        (
            axes[1, 0],
            [
                ("reported_color_precision", "Signal precision"),
                ("correct_color_recall", "Signal recall"),
            ],
            "Traffic light reference evaluation",
        ),
    ]:
        for offset, (key, label) in enumerate(fields):
            values = [
                summaries[p].get(key, summaries[p]["traffic_lights"].get(key))
                for p in policies
            ]
            bars = axis.bar(
                x + (offset - 0.5) * 0.34,
                [100 * value if value is not None else np.nan for value in values],
                0.34,
                label=label,
                color=["#4775a7", "#259789"][offset],
            )
            axis.bar_label(bars, fmt="%.1f", fontsize=9, padding=3)
        axis.set(
            title=title,
            ylabel="Percent",
            ylim=(0, 120),
            xticks=x,
            xticklabels=names,
            yticks=np.arange(0, 101, 20),
        )
        axis.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    savings = report["quality_pairing"]["saving_ms_by_repetition"]
    bars = axes[1, 1].bar(
        np.arange(len(savings)) + 1,
        savings,
        color=["#259789" if value >= 0 else "#b95555" for value in savings],
    )
    axes[1, 1].bar_label(bars, fmt="%.1f", padding=3)
    axes[1, 1].axhline(0, color="#778293", linewidth=1)
    axes[1, 1].set(
        title="Mean time saved by the quality policy",
        xlabel="Counterbalanced repetition",
        ylabel="Milliseconds per observation",
        xticks=np.arange(len(savings)) + 1,
        ylim=(
            min(0, min(savings)) - max(5, abs(min(savings)) * 0.24),
            max(5, max(savings) * 1.2),
        ),
    )
    for axis in axes.flat:
        axis.grid(axis="y", alpha=0.16)
        axis.set_axisbelow(True)
    figure.suptitle(
        "CPU policy comparison", x=0.055, ha="left", fontsize=19, weight="bold"
    )
    figure.text(
        0.055,
        0.016,
        f"{report['observations']} development scenes across {report['sequences']} driving sequences. Repetitions reuse the same scenes. Positive saving means the quality policy was faster.",
        fontsize=10,
        color="#526174",
    )
    figure.tight_layout(rect=(0.02, 0.045, 0.99, 0.95), h_pad=2.8, w_pad=2.4)
    figure.savefig(directory / "policy_graphs.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def write_result_text(directory):
    report = read_json(directory / "report.json")
    fastest = min(
        report["policies"],
        key=lambda policy: report["policies"][policy]["latency"]["mean_ms"],
    )
    saving = report["quality_pairing"]["mean_saving_ms"]
    action = "saved" if saving >= 0 else "added"
    lines = [
        "Traffic journal policy comparison.",
        "",
        f"{report['observations']} development scenes across {report['sequences']} driving sequences. {report['repetitions']} repetitions and {report['attempts_per_policy']} measured attempts per policy. Observation deadline {report['deadline_seconds']:.1f} seconds.",
        "",
        report["method"],
        "",
        f"The fastest mean runtime was {LABELS[fastest]}. The quality policy {action} {abs(saving):.2f} milliseconds per observation on average relative to adaptive routing without quality.",
        "",
        f"Human caption reviews completed. {report['human_caption_reviews_completed']} of {report['observations']}.",
    ]
    for policy, result in report["policies"].items():
        signal = result["traffic_lights"]
        precision = signal["reported_color_precision"]
        recall = signal["correct_color_recall"]
        precision_text = (
            f"{precision * 100:.2f} percent" if precision is not None else "unavailable"
        )
        recall_text = (
            f"{recall * 100:.2f} percent" if recall is not None else "unavailable"
        )
        lines.extend(
            [
                "",
                f"{LABELS[policy]}.",
                f"Mean latency {result['latency']['mean_ms']:.2f} milliseconds. P95 latency {result['latency']['p95_ms']:.2f} milliseconds. Maximum latency {result['latency']['maximum_ms']:.2f} milliseconds.",
                f"Published {result['candidate_captions']} of {result['attempts']} attempts. Larger model calls {result['large_calls']}. Escalations {result['escalations']}. Quality abstentions {result['quality_abstentions']}. Deadline misses {result['deadline_misses']}.",
                f"Reference verified signal color precision {precision_text}. Correct color recall {recall_text}. Correct reported colors {signal['correct_colors']} of {signal['reported_colors']}. Resolved reference lights {signal['resolved_reference_lights']}.",
            ]
        )
    lines.extend(["", report["limits"]])
    (directory / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_results(directory):
    report = read_json(directory / "report.json")
    report.setdefault("runtime_environment", runtime_metadata())
    for policy in ("small_only", "large_only"):
        run = next(row for row in report["runs"] if row["policy"] == policy)
        pipeline = read_json(directory / run["directory"] / "metadata.json")["pipeline"]
        role = "small" if policy == "small_only" else "large"
        report.setdefault("model_architectures", {})[role] = pipeline[role][
            "architecture"
        ]
        report.setdefault("inference_threads", pipeline["perception"]["threads"])
    write_json(directory / "report.json", report)
    render_results(directory)
    write_result_text(directory)


def run_policy_comparison(study, directory, *, output_directory=None, repetitions=4):
    from src.focused_workflow import _prepared

    _prepared(study, directory)
    orders = policy_orders(repetitions)
    output = (output_directory or directory.parent / "policy_comparison").resolve()
    package = directory / "journal_quality"
    scenes, metadata, _ = load_quality_package(package)
    profile_path = directory / "journal_single" / "runtime" / "profile.json"
    configuration = {
        "protocol": PROTOCOL,
        "repetitions": repetitions,
        "orders": [list(order) for order in orders],
        "source_profile_sha256": _digest(profile_path),
        "source_observations_sha256": metadata["observations_sha256"],
        "observations": len(scenes),
        "runtime_source_sha256": {
            name: _digest(Path(__file__).with_name(name))
            for name in (
                "journal_runtime.py",
                "journal_grounding.py",
                "journal_fusion.py",
                "traffic.py",
                "quality.py",
                "journal_workflow.py",
                "deadline_worker.py",
                "video.py",
                "signal_recovery.py",
            )
        },
    }
    if output.exists():
        if read_json(output / "configuration.json") != configuration:
            raise ValueError(
                "Use a new comparison directory for different inputs or repetition counts."
            )
    else:
        output.mkdir(parents=True)
        (output / "profile.json").write_bytes(profile_path.read_bytes())
        write_json(output / "configuration.json", configuration)
    if _digest(output / "profile.json") != configuration["source_profile_sha256"]:
        raise ValueError("The comparison profile changed.")
    rows = [
        {
            key: scene[key]
            for key in (
                "observation_id",
                "sequence_id",
                "timestamp_raw",
                "input_pixel_hash",
            )
        }
        | {"split": "development"}
        for scene in scenes
    ]
    observations = study._inventory()
    membership = {
        scene["observation_id"]: scene["input_pixel_hash"] for scene in scenes
    }
    references = {identity: observations[identity].labels for identity in membership}
    all_records = {policy: [] for policy in POLICIES}
    runs, savings = [], []
    for repeat, order in enumerate(orders, 1):
        measured = {}
        for policy in order:
            name = f"repeat_{repeat:02d}_{policy}"
            target = output / name
            print(f"Repetition {repeat}/{repetitions}. {LABELS[policy]}.", flush=True)
            if not (target / "metadata.json").is_file():
                benchmark_observations(
                    observations,
                    rows,
                    profile_path=output / "profile.json",
                    output_directory=target,
                    policy=policy,
                )
                records = _share_frames(target, output / "frames", membership)
            else:
                records = read_jsonl(target / "journal.jsonl")
            run = read_json(target / "metadata.json")
            if (
                run["profile_sha256"] != configuration["source_profile_sha256"]
                or run["pipeline"]["policy"] != policy
            ):
                raise ValueError(
                    "A comparison run changed its frozen profile or policy."
                )
            if (
                len(records) != len(membership)
                or {
                    row["observation_id"]: row.get("input_pixel_hash")
                    for row in records
                }
                != membership
            ):
                raise ValueError(
                    "Comparison policies must use identical complete observation membership and pixels."
                )
            if any(
                row["quality_measured"] is not (policy == ADAPTIVE)
                for row in records
                if "quality_measured" in row
            ):
                raise ValueError(
                    "Only the quality policy may perform operational quality measurement."
                )
            all_records[policy].extend(records)
            measured[policy] = records
            runs.append(
                {
                    "repeat": repeat,
                    "policy": policy,
                    "directory": name,
                    "journal_sha256": _digest(target / "journal.jsonl"),
                    "summary": run["summary"],
                }
            )
        baseline = np.mean(
            [row["timings_ns"]["total"] for row in measured[UNCERTAINTY_ONLY]]
        )
        quality = np.mean([row["timings_ns"]["total"] for row in measured[ADAPTIVE]])
        savings.append(float((baseline - quality) / 1e6))
    if _digest(profile_path) != configuration["source_profile_sha256"]:
        raise ValueError("The active profile changed during policy comparison.")
    if any(
        _digest(Path(__file__).with_name(name)) != digest
        for name, digest in configuration["runtime_source_sha256"].items()
    ):
        raise ValueError("The measured runtime changed during policy comparison.")
    load_quality_package(package)
    reviews = reviewed_quality_rows(package, scenes)
    write_jsonl(output / "human_reviews.jsonl", reviews)
    profile = read_json(profile_path)
    report = configuration | {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sequences": len({row["sequence_id"] for row in scenes}),
        "attempts_per_policy": len(scenes) * repetitions,
        "deadline_seconds": profile["deadline_ns"] / 1e9,
        "quality_gate_mode": profile.get("quality_gate_mode"),
        "human_caption_reviews_completed": sum(
            row["caption_outcome"] is not None for row in reviews
        ),
        "human_reviews_sha256": _digest(output / "human_reviews.jsonl"),
        "policies": {
            policy: summarize_policy(records, references)
            | {"human_review": _human_review_summary(scenes, reviews, records)}
            for policy, records in all_records.items()
        },
        "quality_pairing": {
            "saving_ms_by_repetition": savings,
            "mean_saving_ms": float(np.mean(savings)),
        },
        "runs": runs,
        "method": "Fresh serial inference through the shared footage worker. Four repetitions counterbalance policy position and immediate order. The original scene order is identical for every policy. Timings include decode, original PNG storage, IPC, processing and provisional payload writing. Initialization and warmup precede timing. Identical frame exports are shared after each measured run, outside observation timing.",
        "limits": "These fifty scenes informed development and quality thresholds. Four repeated attempts per scene are not four independent driving trials. Signal metrics compare published resolved colors with all DTLD reference lights at IoU 0.3. Missed and withheld signals remain in recall denominators. Vehicle factual accuracy and caption usefulness require explicit human reviews. No factual verdicts are inferred from model confidence. The experimental gate is unchanged.",
    }
    write_json(output / "report.json", report)
    export_results(output)
    return report
