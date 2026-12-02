"""Export scenes and grade signal facts and agreement with vehicle supervision."""

from __future__ import annotations

import shutil
from collections import Counter
from html import escape
from pathlib import Path

import cv2
import numpy as np

from src.evaluate import read_jsonl
from src.experiment import ADAPTIVE, POLICIES, read_json, write_json, write_jsonl
from src.journal_export import display_caption, selected_structure
from src.journal_grounding import (
    DISPLAY_POSITIONS,
    VEHICLE_LIMIT,
    objects_from_observation,
)
from src.journal_quality import load_quality_package
from src.journal_single_training import _digest
from src.nearby_map import GEOMETRY_VERSION, NearbySettings
from src.policy_comparison import LABELS, published_lights
from src.quality import SharpnessNormalization
from src.study_data import pixel_hash
from src.traffic_evaluate import evaluate_lights, sanitize_reference_signals
from src.vehicle_grading import (
    MEANING,
    render_vehicle_results,
    summarize_vehicle_checks,
    vehicle_check,
)

NOTICE = (
    "Prototype evaluation on fifty scenes. Automatic grading verifies traffic "
    "light claims against independent DTLD annotations. Vehicle positions, size "
    "flags and ordering are scored for agreement with automatic training "
    "annotations. Independent vehicle and whole caption correctness remain unverified."
)
STYLE = """
body{font:15px/1.5 system-ui,sans-serif;color:#203046;background:#f5f7fa;margin:0}
main{max-width:1400px;margin:auto;padding:24px}h1{font-size:28px;margin:8px 0}
h2{font-size:20px}a{color:#285a9b}nav{display:flex;gap:20px;flex-wrap:wrap}
.cards,.grid{display:grid;gap:16px;grid-template-columns:repeat(auto-fit,minmax(270px,1fr))}
.card,article,.notice{background:white;border:1px solid #dce2ea;border-radius:8px;padding:18px;margin:14px 0}
.card h2{margin:0 0 8px}.notice{border-left:5px solid #bf8743}
.thumb{display:block;width:100%;border-radius:5px}.grid a{text-decoration:none;color:inherit}
.grid p{margin:5px 0}.muted{color:#607084;font-size:13px}.image{position:relative;line-height:0}
.image img{width:100%;display:block}.image svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.image text{font:600 19px system-ui;paint-order:stroke;stroke:white;stroke-width:3px}
.image .vehicle-boxes text{font-size:28px;fill:#5be4ff;stroke:#10202f;stroke-width:5px}
.image .light-boxes text{font-size:28px;stroke:#10202f;stroke-width:5px}
[hidden]{display:none!important}
.geometry-controls{display:flex;align-items:center;gap:18px;flex-wrap:wrap;margin:14px 0}
.geometry-controls select{font:inherit;margin-left:6px;padding:4px}
pre{white-space:pre-wrap;font:14px/1.6 system-ui}table{border-collapse:collapse;width:100%;font-size:13px}
td,th{text-align:left;border-bottom:1px solid #e0e5ed;padding:8px;vertical-align:top}
.metrics{display:flex;gap:18px;flex-wrap:wrap}.metrics span{font-size:13px}
.status{font-size:13px;color:#607084}
code{overflow-wrap:anywhere}summary{cursor:pointer}
"""
GRADE_LABELS = {
    "reported_signals_correct": "Reported signal colors match",
    "incorrect_signal_color": "Incorrect signal color",
    "partly_verifiable": "Unverified signal claim",
    "no_resolved_signal_claims": "No resolved signal claims",
    "abstained": "Abstained",
}
SIGNAL_COLORS = {
    "red": "#dc3030",
    "green": "#21a267",
    "yellow": "#d99b00",
    "red_yellow": "#d96a00",
}


def _page(title, body):
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{escape(title)}</title><style>{STYLE}</style><main>{body}</main></html>"
    )


def signal_check(record, labels, size):
    references, invalid = sanitize_reference_signals(labels, tuple(size))
    predictions = published_lights(record)
    result = evaluate_lights(predictions, references)
    result["published_resolved_colors"] = len(predictions)
    result["invalid_reference_boxes_excluded"] = invalid
    correct = wrong = unknown = 0
    for pair in result["pairs"]:
        if pair["reference_color"] == "unknown":
            unknown += 1
        elif pair["predicted_color"] == pair["reference_color"]:
            correct += 1
        else:
            wrong += 1
    unmatched = len(predictions) - len(result["pairs"])
    status = (
        "abstained"
        if not record.get("final_caption") or record.get("deadline_missed")
        else "no_resolved_signal_claims"
        if not predictions
        else "incorrect_signal_color"
        if wrong
        else "partly_verifiable"
        if unknown or unmatched
        else "reported_signals_correct"
    )
    return {
        "grade": {
            "status": status,
            "correct_signal_colors": correct,
            "incorrect_signal_colors": wrong,
            "unknown_reference_colors": unknown,
            "unmatched_reported_signals": unmatched,
            "reported_signal_colors": len(predictions),
        },
        "whole_caption_correct": False if wrong else None,
        "vehicle_reference_available": False,
        "reference_signals": list(references),
        "published_signals": predictions,
        "traffic_light_evaluation": result,
        "scope": "Independent DTLD signal annotations verify signal color claims. Contradicted signal facts are marked incorrect. Matching signals do not establish complete caption or vehicle correctness.",
    }


def _reference_overlay(labels, size):
    shapes = []
    for number, row in enumerate(labels, 1):
        color = SIGNAL_COLORS.get(row.get("attributes", {}).get("state"), "#7c8798")
        left, top, width, height = (row[key] for key in ("x", "y", "w", "h"))
        shapes.append(
            f'<rect x="{left}" y="{top}" width="{width}" height="{height}" fill="none" stroke="{color}" stroke-width="3"/>'
            f'<text x="{left}" y="{max(22, top - 5)}" fill="{color}">R{number}</text>'
        )
    return f'<svg id="reference" hidden viewBox="0 0 {size[0]} {size[1]}">{"".join(shapes)}</svg>'


def _light_overlay(objects, facts, size, policy):
    lights = {row["id"]: row for row in objects if row["kind"] == "light"}
    shapes = []
    for fact in (facts or {}).get("lights", []):
        row = lights[fact["id"]]
        left, top, right, bottom = row["box"]
        color = SIGNAL_COLORS.get(fact["color"], "#d8dfeb")
        shapes.append(
            f'<g data-light-id="{fact["id"]}" data-color="{escape(fact["color"], quote=True)}">'
            f"<title>L{fact['id']}. {escape(fact['color'])}.</title>"
            f'<rect x="{left:.3f}" y="{top:.3f}" width="{right - left:.3f}" height="{bottom - top:.3f}" fill="none" stroke="{color}" stroke-width="4"/>'
            f'<text x="{max(5, left + 5):.3f}" y="{max(30, top - 9):.3f}" fill="{color}">L{fact["id"]}</text></g>'
        )
    hidden = "" if policy == ADAPTIVE else " hidden"
    return (
        f'<svg class="light-boxes" data-policy="{policy}"{hidden} '
        f'viewBox="0 0 {size[0]} {size[1]}" role="img" '
        f'aria-label="Journal traffic lights for {escape(LABELS[policy], quote=True)}">'
        + "".join(shapes)
        + "</svg>"
    )


def _vehicle_overlay(objects, size, policy):
    shapes = []
    for row in objects:
        if row["kind"] != "vehicle" or row["id"] > VEHICLE_LIMIT:
            continue
        left, top, right, bottom = row["box"]
        shapes.append(
            f'<g data-vehicle-id="{row["id"]}">'
            f"<title>V{row['id']}. {escape(row['class_name'])}.</title>"
            f'<rect x="{left:.3f}" y="{top:.3f}" width="{right - left:.3f}" height="{bottom - top:.3f}" fill="none" stroke="#5be4ff" stroke-width="4"/>'
            f'<text x="{max(5, left + 5):.3f}" y="{max(30, top - 9):.3f}">V{row["id"]}</text></g>'
        )
    hidden = "" if policy == ADAPTIVE else " hidden"
    return (
        f'<svg class="vehicle-boxes" data-policy="{policy}"{hidden} '
        f'viewBox="0 0 {size[0]} {size[1]}" role="img" '
        f'aria-label="Detected vehicles for {escape(LABELS[policy], quote=True)}">'
        + "".join(shapes)
        + "</svg>"
    )


def unique_scene_grades(records):
    grouped = {}
    for row in records:
        grouped.setdefault(row["observation_id"], set()).add(
            row["automatic_check"]["grade"]["status"]
        )
    counts = Counter(
        next(iter(statuses)) if len(statuses) == 1 else "varies_by_repetition"
        for statuses in grouped.values()
    )
    return {key: counts[key] for key in (*GRADE_LABELS, "varies_by_repetition")}


def _vehicle_table(check):
    if check is None:
        return ""
    rows = []
    for comparison in check["comparisons"]:
        expected = comparison["expected"]
        actual = comparison["published"]
        values = [f"V{comparison['id']}"]
        for field in ("position", "risk", "ahead_of"):
            reported = str(actual[field]) if actual else "Withheld"
            target = str(expected[field])
            if field == "position":
                reported = DISPLAY_POSITIONS.get(reported, reported)
                target = DISPLAY_POSITIONS[target]
            values.append(f"{reported} / {target}")
        values.append(
            "Agrees" if all(comparison["matches"].values()) else "Differs or withheld"
        )
        rows.append(
            "<tr>" + "".join(f"<td>{escape(value)}</td>" for value in values) + "</tr>"
        )
    body = (
        "<table><tr><th>Vehicle</th><th>Position, output / target</th>"
        "<th>Size flag, output / target</th><th>Ahead of, output / target</th>"
        "<th>Teacher agreement</th></tr>" + "".join(rows) + "</table>"
        if rows
        else "<p>No scorable vehicle targets.</p>"
    )
    if check["unscored_vehicle_ids"]:
        body += f"<p>Outside the frozen annotation filter. {escape(str(check['unscored_vehicle_ids']))}.</p>"
    if check["unexpected_vehicle_ids"]:
        body += f"<p>Unexpected vehicle IDs. {escape(str(check['unexpected_vehicle_ids']))}.</p>"
    return "<h3>Vehicle teacher agreement</h3>" + body


def _scene_page(scene, outputs, references):
    number = scene["scene_number"]
    quality = scene["quality"]
    measurements = [
        ("Normalized sharpness", f"{scene['normalized_sharpness']:.3f}"),
        ("Contrast", f"{quality['contrast_p90']:.3f}"),
        ("Mean brightness", f"{quality['mean_intensity']:.3f}"),
        ("Dark pixels", f"{quality['dark_fraction'] * 100:.4f}%"),
        ("Bright pixels", f"{quality['bright_fraction'] * 100:.4f}%"),
        ("Laplacian variance", f"{quality['laplacian_variance']:.2f}"),
    ]
    metrics = "".join(
        f"<span>{label}<br><strong>{value}</strong></span>"
        for label, value in measurements
    )
    cards, geometry, geometry_options = [], [], []
    for policy in POLICIES:
        measured = [row for row in outputs if row["policy"] == policy]
        first = measured[0]
        geometry.append(_vehicle_overlay(first["objects"], scene["input_size"], policy))
        geometry.append(
            _light_overlay(
                first["journal_objects"], first["facts"], scene["input_size"], policy
            )
        )
        selected = " selected" if policy == ADAPTIVE else ""
        geometry_options.append(
            f'<option value="{policy}"{selected}>{escape(LABELS[policy])}</option>'
        )
        evaluation = first["automatic_check"]["traffic_light_evaluation"]
        pairs = {row["prediction_index"]: row for row in evaluation["pairs"]}
        claims = []
        for index, prediction in enumerate(
            first["automatic_check"]["published_signals"]
        ):
            pair = pairs.get(index)
            expected = pair["reference_color"] if pair else None
            status = (
                "Unmatched detection"
                if pair is None
                else "Reference color unknown"
                if expected == "unknown"
                else "Color matches reference"
                if prediction["color"] == expected
                else "Color differs from reference"
            )
            claims.append(
                f"<tr><td>{escape(prediction['color'])}</td><td>{escape(expected or 'No matched reference')}</td><td>{status}</td></tr>"
            )
        claims_table = (
            "<table><tr><th>Reported</th><th>Expected</th><th>Automatic check</th></tr>"
            + "".join(claims)
            + "</table>"
            if claims
            else "<p>No resolved signal color was published.</p>"
        )
        changed = len({(row["caption"], row["selected_model"]) for row in measured}) > 1
        cards.append(
            f"<article><h2>{escape(LABELS[policy])}</h2>"
            f"<div class='status'>Repetition 1. {escape(first['status'])}. {first['latency_ms']:.1f} ms. Selected model {escape(first['selected_model'] or 'none')}.</div>"
            f"<p><strong>{GRADE_LABELS[first['automatic_check']['grade']['status']]}</strong></p>"
            f"<pre>{escape(display_caption(first['caption'] or 'No caption published.'))}</pre>{claims_table}"
            + _vehicle_table(first.get("vehicle_check"))
            + f"<p class='muted'>{evaluation['all']['matched_color_correct']} correct reported colors. "
            f"{evaluation['all']['resolved_reference']} resolved reference lights in the scene.</p>"
            + (
                "<p class='muted'>An output or model selection changed across repetitions. All variants are retained in predictions.jsonl.</p>"
                if changed
                else ""
            )
            + "<p class='muted'>Vehicle scores measure agreement with automatic training annotations. A matching grade does not certify complete caption correctness.</p></article>"
        )
    reference_rows = "".join(
        f"<tr><td>R{index}</td><td>{escape(row.get('attributes', {}).get('state', 'unknown'))}</td>"
        f"<td>{escape(str([row[key] for key in ('x', 'y', 'w', 'h')]))}</td></tr>"
        for index, row in enumerate(references, 1)
    )
    return _page(
        f"Scene {number:02d}",
        "<nav><a href='../index.html'>All scenes</a><a href='../../../README.md'>Project guide</a></nav>"
        f"<h1>Scene {number:02d}. {escape(scene['role'].capitalize())}.</h1>"
        f"<p>{escape(scene['sequence_id'])}</p>"
        f"<div class='image'><img src='../{scene['image_path']}' alt='Original scene {number}'>{_reference_overlay(references, scene['input_size'])}{''.join(geometry)}</div>"
        "<div class='geometry-controls'>"
        "<label><input id='show-vehicles' type='checkbox' checked onchange='updateGeometry()'> Vehicle boxes, V</label>"
        "<label><input id='show-lights' type='checkbox' checked onchange='updateGeometry()'> Journal light boxes, L</label>"
        "<label for='geometry-policy'>Policy<select id='geometry-policy' onchange='updateGeometry()'>"
        + "".join(geometry_options)
        + "</select></label>"
        "<label><input id='show-reference' type='checkbox' onchange=\"document.getElementById('reference').toggleAttribute('hidden',!this.checked)\"> Dataset reference boxes, R</label></div>"
        f"<div class='metrics'>{metrics}</div><div class='cards'>{''.join(cards)}</div>"
        f"<details><summary>Independent traffic light references, {len(references)}</summary><table><tr><th>Reference</th><th>Color</th><th>Pixel box, x y width height</th></tr>{reference_rows}</table></details>"
        f"<p class='muted'>Original source. <code>{escape(scene['original_relative_path'])}</code></p>"
        "<p class='muted'>Boxes are drawn only in this viewer. Saved pixels and frozen model inputs remain unchanged.</p>"
        "<script>function updateGeometry(){"
        "const policy=document.getElementById('geometry-policy').value;"
        "[['vehicle-boxes','show-vehicles'],['light-boxes','show-lights']].forEach(([kind,control])=>{"
        "const visible=document.getElementById(control).checked;"
        "document.querySelectorAll('.'+kind).forEach(overlay=>{"
        "overlay.toggleAttribute('hidden',!visible||overlay.dataset.policy!==policy);"
        "});});}</script>",
    )


def _grade_vehicles(records, directory, comparison):
    source = directory / "journal_review50"
    settings_path = source / "annotation_settings.json"
    protocol = read_json(source / "partition.json")
    if _digest(settings_path) != protocol["annotation_settings_sha256"]:
        raise ValueError("The frozen vehicle annotation settings changed.")
    settings = NearbySettings(**read_json(settings_path))
    expected = {
        (row["policy"], row["repeat"], row["observation_id"]): row for row in records
    }
    if len(expected) != len(records):
        raise ValueError("The saved outputs repeat a measured observation.")
    checks = []
    seen = set()
    for run in comparison["runs"]:
        path = (
            directory.parent / "policy_comparison" / run["directory"] / "journal.jsonl"
        )
        if _digest(path) != run["journal_sha256"]:
            raise ValueError("A frozen policy journal changed.")
        for original in read_jsonl(path):
            key = (run["policy"], run["repeat"], original["observation_id"])
            if key not in expected or key in seen:
                raise ValueError(
                    "Vehicle grading found changed observation membership."
                )
            compact = expected[key]
            facts = (
                selected_structure(original).get("journal_facts")
                if original.get("final_caption")
                else None
            )
            if (
                compact["caption"] != original["final_caption"]
                or compact["facts"] != facts
            ):
                raise ValueError("The exported vehicle predictions changed.")
            check = vehicle_check(original, original["input_size"], settings)
            compact["vehicle_check"] = check
            compact["journal_objects"] = selected_structure(original).get("objects", [])
            perception = original.get("perception")
            compact["objects"] = (
                objects_from_observation(perception)
                if perception is not None
                else selected_structure(original).get("objects", [])
            )
            checks.append(
                {
                    "observation_id": original["observation_id"],
                    "policy": run["policy"],
                    "repeat": run["repeat"],
                    "vehicle_check": check,
                }
            )
            seen.add(key)
    if seen != set(expected):
        raise ValueError("Vehicle grading is missing measured observations.")
    summaries = {}
    for policy in POLICIES:
        rows = [row for row in checks if row["policy"] == policy]
        summary = summarize_vehicle_checks([row["vehicle_check"] for row in rows])
        statuses = {}
        for row in rows:
            statuses.setdefault(row["observation_id"], set()).add(
                row["vehicle_check"]["status"]
            )
        summary["unique_scenes"] = len(statuses)
        summary["unique_scorable_vehicle_instances"] = len(
            {
                (row["observation_id"], target["id"])
                for row in rows
                for target in row["vehicle_check"]["expected"]
            }
        )
        summary["unique_scene_status_counts"] = dict(
            Counter(
                next(iter(values)) if len(values) == 1 else "varies_by_repetition"
                for values in statuses.values()
            )
        )
        summary["per_repetition"] = {
            str(repeat): summarize_vehicle_checks(
                [row["vehicle_check"] for row in rows if row["repeat"] == repeat]
            )
            for repeat in range(1, comparison["repetitions"] + 1)
        }
        summaries[policy] = summary
    provenance = {
        "meaning": MEANING,
        "annotation_settings_sha256": _digest(settings_path),
        "annotation_settings": read_json(settings_path),
        "geometry_version": GEOMETRY_VERSION,
        "alignment_iou": 0.5,
        "vehicle_limit_per_caption": VEHICLE_LIMIT,
        "scoring_unit": "Saved vehicle clauses across four measured repetitions of fifty images. Repetitions are not independent scenes. Per repetition summaries are retained.",
        "coverage": "Published agreement excludes withheld clauses. Matching over all targets counts withheld clauses as missing. Boxes outside the original annotation filter are unscored.",
        "relative_order": "The ahead of field includes zero for no relation. Positive relation precision and recall are also reported.",
        "source_sha256": {
            name: _digest(Path(__file__).parent / name)
            for name in (
                "nearby_map.py",
                "journal_grounded_training.py",
                "journal_grounding.py",
                "vehicle_grading.py",
            )
        },
    }
    return summaries, checks, provenance


def _write_scene_index(data_root):
    target = data_root / "experiment_scenes_50"
    cards = "".join(
        f"<a class='card' href='scenes/scene_{row['scene_number']:02d}.html'><img class='thumb' loading='lazy' src='{row['image_path']}' alt='Scene {row['scene_number']}'><h2>Scene {row['scene_number']:02d}</h2><p>{escape(row['sequence_id'].split('/')[0])}</p><p class='muted'>{escape(row['observation_id'][:12])}</p></a>"
        for row in read_jsonl(target / "manifest.jsonl")
    )
    body = (
        "<nav><a href='../../README.md'>Project guide</a><a href='metadata.json'>Experiment metadata</a><a href='manifest.jsonl'>Scene manifest</a><a href='reference_labels.jsonl'>Signal references</a><a href='predictions.jsonl'>Frozen outputs</a><a href='vehicle_checks.jsonl'>Vehicle checks</a></nav>"
        f"<h1>Experiment scenes, 50</h1><div class='notice'>{NOTICE}</div><div class='grid'>{cards}</div>"
    )
    (target / "index.html").write_text(
        _page("Experiment scenes", body), encoding="utf-8"
    )


def _write_scene_pages(data_root, records):
    bundle = data_root / "experiment_scenes_50"
    by_scene = {}
    for row in records:
        by_scene.setdefault(row["observation_id"], []).append(row)
    for scene in read_jsonl(bundle / "manifest.jsonl"):
        outputs = sorted(
            by_scene[scene["observation_id"]],
            key=lambda row: (row["repeat"], POLICIES.index(row["policy"])),
        )
        (bundle / "scenes" / f"scene_{scene['scene_number']:02d}.html").write_text(
            _scene_page(
                scene, outputs, outputs[0]["automatic_check"]["reference_signals"]
            ),
            encoding="utf-8",
        )
    _write_scene_index(data_root)


def grade_experiment_data(data_root, directory):
    bundle = data_root / "experiment_scenes_50"
    records = read_jsonl(bundle / "predictions.jsonl")
    metadata = read_json(bundle / "metadata.json")
    if _digest(bundle / "predictions.jsonl") != metadata["predictions_sha256"]:
        raise ValueError("The exported caption predictions changed.")
    source_report = directory.parent / "policy_comparison" / "report.json"
    if _digest(source_report) != metadata["source_policy_report_sha256"]:
        raise ValueError("The frozen reference comparison changed.")
    comparison = read_json(source_report)
    vehicle_summaries, vehicle_checks, vehicle_provenance = _grade_vehicles(
        records, directory, comparison
    )
    write_jsonl(bundle / "vehicle_checks.jsonl", vehicle_checks)
    summaries = {}
    for policy in POLICIES:
        selected = [row for row in records if row["policy"] == policy]
        grades = Counter(row["automatic_check"]["grade"]["status"] for row in selected)
        correct = sum(
            row["automatic_check"]["grade"]["correct_signal_colors"] for row in selected
        )
        reported = sum(
            row["automatic_check"]["grade"]["reported_signal_colors"]
            for row in selected
        )
        reference = sum(
            row["automatic_check"]["traffic_light_evaluation"]["all"][
                "resolved_reference"
            ]
            for row in selected
        )
        expected = comparison["policies"][policy]["traffic_lights"]
        if (correct, reported, reference) != (
            expected["correct_colors"],
            expected["reported_colors"],
            expected["resolved_reference_lights"],
        ):
            raise ValueError(
                "Automatic grades disagree with the frozen reference evaluation."
            )
        summaries[policy] = {
            "attempts": len(selected),
            "unique_scenes": len({row["observation_id"] for row in selected}),
            "caption_grade_counts": {key: grades[key] for key in GRADE_LABELS},
            "unique_scene_grade_counts": unique_scene_grades(selected),
            "reported_signal_colors": reported,
            "reference_confirmed_colors": correct,
            "resolved_reference_lights": reference,
            "reference_verified_precision": correct / reported if reported else None,
            "correct_color_recall": correct / reference if reference else None,
            "contradicted_signal_colors": sum(
                row["automatic_check"]["grade"]["incorrect_signal_colors"]
                for row in selected
            ),
            "unverified_signal_colors": sum(
                row["automatic_check"]["grade"]["unknown_reference_colors"]
                + row["automatic_check"]["grade"]["unmatched_reported_signals"]
                for row in selected
            ),
            "whole_caption_pass_rate": None,
            "vehicle_factual_accuracy": None,
            "vehicle_teacher_agreement": vehicle_summaries[policy],
        }
    report = {
        "evaluation_role": "prototype_evaluation",
        "unique_scenes": 50,
        "measured_repetitions": comparison["repetitions"],
        "grading_input_sha256": _digest(bundle / "predictions.jsonl"),
        "source_policy_report_sha256": metadata["source_policy_report_sha256"],
        "policies": summaries,
        "rubric": GRADE_LABELS,
        "scope": NOTICE,
        "method": "Match published resolved traffic light claims to independent DTLD reference boxes at IoU 0.3. Compare the matched signal states. Unknown reference states and unmatched detections remain unverified. Missed and withheld reference lights remain in recall denominators. A contradicted signal claim fails that labelled fact. No complete caption receives an automatic factual pass without independent vehicle references.",
        "quality_calibration_scenes": metadata["quality_calibration_scenes"],
        "human_review_files_modified": False,
        "vehicle_grading": vehicle_provenance
        | {"checks_sha256": _digest(bundle / "vehicle_checks.jsonl")},
    }
    output = directory.parent / "automatic_caption_grading"
    output.mkdir(exist_ok=True)
    write_json(output / "report.json", report)
    lines = [
        "Automatic caption grading.",
        "",
        NOTICE,
        "",
        report["method"],
        "",
        "Scene grade counts count each image once. Signal claim totals include all four measured repetitions of the same fifty images.",
    ]
    table_rows = []
    for policy, summary in summaries.items():
        precision = summary["reference_verified_precision"]
        recall = summary["correct_color_recall"]
        precision_text = (
            f"{precision * 100:.2f}" if precision is not None else "Unavailable"
        )
        recall_text = f"{recall * 100:.2f}" if recall is not None else "Unavailable"
        counts = summary["unique_scene_grade_counts"]
        table_rows.append(
            [
                LABELS[policy],
                str(summary["unique_scenes"]),
                precision_text,
                recall_text,
                str(counts["incorrect_signal_color"]),
                str(counts["partly_verifiable"]),
                str(counts["abstained"]),
            ]
        )
        lines.extend(
            [
                "",
                f"{LABELS[policy]}.",
                f"Reference confirmed signal colors. {summary['reference_confirmed_colors']} of {summary['reported_signal_colors']}. Verified precision {precision_text} percent. Correct color recall {recall_text} percent.",
            ]
        )
        lines.extend(
            f"{GRADE_LABELS.get(key, 'Varies by repetition')}. {value} unique scenes."
            for key, value in counts.items()
        )
        vehicles = vehicle_summaries[policy]
        lines.extend(
            [
                "",
                "Vehicle agreement with automatic training annotations.",
                f"Scorable clauses. {vehicles['target_vehicles']}. Compared published clauses. {vehicles['compared_vehicles']}. Missing clauses. {vehicles['missing_vehicle_clauses']}.",
                f"Unique scorable vehicles. {vehicles['unique_scorable_vehicle_instances']}. Counts above include four repetitions of the fifty scenes.",
                f"Unscored instances outside the frozen annotation filter. {vehicles['unscored_vehicle_instances']}.",
            ]
        )
        for field, result in vehicles["fields"].items():
            agreement = result["published_agreement"]
            score = (
                f"{agreement * 100:.2f} percent"
                if agreement is not None
                else "Unavailable"
            )
            lines.append(
                f"{field.replace('_', ' ').capitalize()}. {result['matching']} matching of {result['compared']} compared. Published agreement {score}."
            )
        relation = vehicles["relative_order"]
        lines.append(
            f"Positive relations. {relation['matching_relations']} matching of {relation['expected_relations']} expected. {relation['reported_scorable_relations']} reported."
        )
    lines.extend(["", MEANING, "", vehicle_provenance["coverage"]])
    (output / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    render_vehicle_results(vehicle_summaries, output, LABELS)
    _write_scene_pages(data_root, records)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(12, 4.2))
    axis.axis("off")
    labels = [
        "Policy",
        "Scenes",
        "Signal\nprecision %",
        "Signal\nrecall %",
        "Contradicted\ncaptions",
        "Unverified\ncaptions",
        "Abstained",
    ]
    table = axis.table(
        cellText=table_rows,
        colLabels=labels,
        loc="center",
        cellLoc="center",
        colWidths=[0.28] + [0.12] * 6,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.4)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#dce2ea")
        if row == 0:
            cell.set_facecolor("#23364d")
            cell.set_text_props(color="white", weight="bold")
            cell.set_height(cell.get_height() * 1.25)
        else:
            cell.set_facecolor("#f1f4f8" if row % 2 else "white")
    figure.suptitle(
        "Automatic traffic light claim grading",
        x=0.04,
        ha="left",
        fontsize=17,
        weight="bold",
    )
    figure.text(
        0.04,
        0.83,
        "50 unique scenes. All four measured repetitions are checked for consistency.",
        fontsize=10,
    )
    figure.text(
        0.04,
        0.03,
        "Independent DTLD signal references. Vehicle factual accuracy and whole caption correctness remain unverified.",
        fontsize=9,
    )
    figure.subplots_adjust(left=0.03, right=0.97, top=0.79, bottom=0.13)
    figure.savefig(output / "grading_table.png", dpi=220, bbox_inches="tight")
    plt.close(figure)
    figure, axis = plt.subplots(figsize=(11, 6))
    position = np.arange(len(POLICIES))
    left = np.zeros(len(POLICIES))
    colors = ["#259789", "#b95555", "#d3953d", "#bbc3cf", "#46576d"]
    labels = dict(GRADE_LABELS)
    if any(
        summaries[p]["unique_scene_grade_counts"]["varies_by_repetition"]
        for p in POLICIES
    ):
        labels["varies_by_repetition"] = "Varies by repetition"
        colors.append("#8159a5")
    for (status, label), color in zip(labels.items(), colors, strict=True):
        values = np.array(
            [
                summaries[p]["unique_scene_grade_counts"][status]
                / summaries[p]["unique_scenes"]
                * 100
                for p in POLICIES
            ]
        )
        axis.barh(position, values, left=left, color=color, label=label)
        for row, value in enumerate(values):
            if value >= 7:
                axis.text(
                    left[row] + value / 2,
                    row,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if status == "abstained" else "#152236",
                )
        left += values
    axis.set(
        yticks=position,
        yticklabels=[LABELS[p] for p in POLICIES],
        xlabel="Percent of unique scenes",
        xlim=(0, 100),
        title="Automatic traffic light claim grades",
    )
    axis.invert_yaxis()
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    figure.text(
        0.03,
        0.015,
        "A reported signal match verifies only the labelled signal claims. It does not verify vehicle position or risk.",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.08, 1, 0.97))
    figure.savefig(output / "grading_graph.png", dpi=220, bbox_inches="tight")
    plt.close(figure)
    return report | {"output_directory": str(output.resolve())}


def export_experiment_data(study, directory):
    scenes, source_metadata, _ = load_quality_package(directory / "journal_quality")
    if len(scenes) != 50:
        raise ValueError("This export requires the frozen fifty scene experiment.")
    data_root = study.data_root.resolve()
    role_names = {"experiment": "experiment_scenes_50"}
    if any((data_root / name).exists() for name in role_names.values()):
        raise ValueError(
            "The experiment collection already exists. Use the grading command to refresh its results."
        )
    inventory = study._inventory()
    selected = {row["observation_id"] for row in scenes}
    held_sequences = {row["sequence_id"] for row in scenes}
    fitting = {}
    for name in ("journal_review50", "journal_escalation"):
        folder = directory / name / "data"
        metadata = read_json(folder / "metadata.json")
        fitting[name] = {}
        for split in ("train", "validation"):
            path = folder / f"{split}.jsonl"
            if _digest(path) != metadata["datasets"][split]:
                raise ValueError("The frozen fitting membership changed.")
            rows = read_jsonl(path)
            if any(
                row["observation_id"] in selected
                or row["sequence_id"] in held_sequences
                for row in rows
            ):
                raise ValueError(
                    "An experiment image or sequence entered local model fitting."
                )
            fitting[name][split] = {
                "images": len(rows),
                "sequences": len({row["sequence_id"] for row in rows}),
            }
    comparison = directory.parent / "policy_comparison"
    report = read_json(comparison / "report.json")
    expected_runs = Counter(
        (policy, repeat)
        for policy in POLICIES
        for repeat in range(1, report["repetitions"] + 1)
    )
    if (
        Counter((row["policy"], row["repeat"]) for row in report["runs"])
        != expected_runs
    ):
        raise ValueError(
            "The policy comparison has incomplete or repeated policy runs."
        )
    by_scene = {identity: [] for identity in selected}
    for run in report["runs"]:
        path = comparison / run["directory"] / "journal.jsonl"
        if _digest(path) != run["journal_sha256"]:
            raise ValueError("A frozen policy journal changed.")
        records = read_jsonl(path)
        if (
            len(records) != len(selected)
            or {row["observation_id"] for row in records} != selected
        ):
            raise ValueError("A policy journal changed experiment membership.")
        for row in records:
            source = next(
                scene
                for scene in scenes
                if scene["observation_id"] == row["observation_id"]
            )
            if row["input_pixel_hash"] != source["input_pixel_hash"]:
                raise ValueError("A measured experiment image changed.")
            by_scene[row["observation_id"]].append(
                {
                    "observation_id": row["observation_id"],
                    "policy": run["policy"],
                    "repeat": run["repeat"],
                    "status": row["status"],
                    "caption": row["final_caption"],
                    "selected_model": row.get("selected_model"),
                    "latency_ms": row["timings_ns"]["total"] / 1e6,
                    "deadline_missed": row["deadline_missed"],
                    "facts": selected_structure(row).get("journal_facts")
                    if row["final_caption"]
                    else None,
                    "automatic_check": signal_check(
                        row,
                        inventory[row["observation_id"]].labels,
                        source["input_size"],
                    ),
                }
            )
    profile = read_json(directory / "journal_single" / "runtime" / "profile.json")
    normalization = SharpnessNormalization(**profile["normalization"])
    label_digests = {
        path: _digest(path)
        for path in {inventory[identity].label_file for identity in selected}
    }
    exported = {role: [] for role in role_names}
    source_root = Path(source_metadata["source_directory"])
    for number, source in enumerate(scenes, 1):
        role = "experiment"
        target = data_root / role_names[role]
        (target / "images").mkdir(parents=True, exist_ok=True)
        (target / "scenes").mkdir(exist_ok=True)
        original = source_root / source["frame_path"]
        image_path = Path("images") / f"scene_{number:02d}.png"
        shutil.copyfile(original, target / image_path)
        frame = cv2.imdecode(
            np.frombuffer((target / image_path).read_bytes(), np.uint8), 1
        )
        if (
            frame is None
            or pixel_hash(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            != source["input_pixel_hash"]
        ):
            raise ValueError("An exported image differs from the frozen model input.")
        if _digest(target / image_path) != source["frame_sha256"]:
            raise ValueError("An exported image changed its original file bytes.")
        observation = inventory[source["observation_id"]]
        scene = {
            "scene_number": number,
            "role": role,
            "observation_id": source["observation_id"],
            "sequence_id": source["sequence_id"],
            "timestamp_raw": source["timestamp_raw"],
            "image_path": image_path.as_posix(),
            "input_size": source["input_size"],
            "input_pixel_hash": source["input_pixel_hash"],
            "image_sha256": source["frame_sha256"],
            "original_relative_path": observation.relative_path,
            "reference_label_file": str(observation.label_file),
            "reference_label_sha256": label_digests[observation.label_file],
            "local_fitting_excluded": True,
            "quality": source["quality"],
            "normalized_sharpness": normalization.scale(
                source["quality"]["laplacian_variance"]
            ),
        }
        exported[role].append(scene)
    metadata = {
        "schema": 1,
        "source_observations_sha256": source_metadata["observations_sha256"],
        "source_policy_report_sha256": _digest(comparison / "report.json"),
        "observations": len(scenes),
        "sequences": len(held_sequences),
        "ordering": "The existing fifty scene review order is preserved.",
        "local_fitting_excluded": True,
        "fitting": fitting,
        "quality_calibration_scenes": 50,
        "evaluation_role": "prototype_evaluation",
        "independent_test_claim_supported": False,
        "notice": NOTICE,
        "automatic_verification": "Independent reference checks cover traffic light colors. Vehicle position, traffic flow and visual conflict flags lack independent reference labels. Matching automatic training targets would measure teacher agreement.",
        "scene_assignments": [
            {
                key: row[key]
                for key in ("scene_number", "role", "observation_id", "sequence_id")
            }
            for rows in exported.values()
            for row in rows
        ],
    }
    for role, rows in exported.items():
        target = data_root / role_names[role]
        write_jsonl(target / "manifest.jsonl", rows)
        outputs = [
            record for scene in rows for record in by_scene[scene["observation_id"]]
        ]
        write_jsonl(target / "predictions.jsonl", outputs)
        write_jsonl(
            target / "reference_labels.jsonl",
            [
                {
                    "observation_id": scene["observation_id"],
                    "traffic_lights": by_scene[scene["observation_id"]][0][
                        "automatic_check"
                    ]["reference_signals"],
                    "vehicle_reference_available": False,
                }
                for scene in rows
            ],
        )
        write_json(
            target / "metadata.json",
            metadata
            | {
                "role": role,
                "images": len(rows),
                "manifest_sha256": _digest(target / "manifest.jsonl"),
                "predictions_sha256": _digest(target / "predictions.jsonl"),
            },
        )
    grade_experiment_data(data_root, directory)
    after = study._inventory()
    if set(after) != set(inventory):
        raise ValueError("The supervisor export changed raw dataset discovery.")
    load_quality_package(directory / "journal_quality")
    return metadata | {"output_directory": str(data_root)}
