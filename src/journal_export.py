"""Save selected camera frames and readable journal views."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

from src.quality import QualityFeatures, SharpnessNormalization


def selected_structure(record: dict) -> dict:
    role = record.get("selected_model") or "small"
    return (record.get(role) or {}).get("structured_output") or {}


def display_caption(caption: str) -> str:
    return caption.replace("Centre, alignment unclear", "Alignment unclear")


def save_journal_frame(directory: Path, frame: np.ndarray, index: int) -> str:
    """Record the original BGR frame as a lossless image beside the journal."""
    relative_path = Path("frames") / f"frame_{index:08d}.png"
    path = directory / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not success:
        raise OSError(f"Could not encode journal frame {path}.")
    with path.open("xb") as stream:
        stream.write(memoryview(encoded))
    return relative_path.as_posix()


def _entry_details(record: dict) -> list[tuple[str, str]]:
    details = []
    if "timestamp_seconds" in record:
        details.append(("Video time", f"{record['timestamp_seconds']:.2f} seconds"))
    if "frame_index" in record:
        details.append(("Frame", str(record["frame_index"])))
    if "timestamp_raw" in record:
        details.append(("Source timestamp", str(record["timestamp_raw"])))
    if "observation_id" in record:
        details.append(("Observation", str(record["observation_id"])))
    details.append(("Status", str(record.get("status", "unknown"))))
    return details


def _quality_details(record: dict, profile: dict) -> list[tuple[str, str]]:
    raw = record.get("quality")
    if raw is None:
        message = (
            "Not measured for this policy."
            if record.get("quality_measured") is False
            else "Measurements unavailable for this entry."
        )
        return [("Measurements", message)]
    quality = QualityFeatures(**raw)
    normalization = (
        SharpnessNormalization(**profile["normalization"])
        if profile.get("normalization") is not None
        else None
    )
    sharpness = (
        normalization.scale(quality.laplacian_variance) if normalization else None
    )
    return [
        (
            "Normalized sharpness",
            f"{sharpness:.3f}" if sharpness is not None else "Unavailable",
        ),
        ("Contrast", f"{quality.contrast_p90:.3f}"),
        ("Mean brightness", f"{quality.mean_intensity:.3f}"),
        ("Dark pixels", f"{quality.dark_fraction * 100:.4f}%"),
        ("Bright pixels", f"{quality.bright_fraction * 100:.4f}%"),
        ("Laplacian variance", f"{quality.laplacian_variance:.2f}"),
    ]


def _object_overlay(record: dict) -> str:
    structured = selected_structure(record)
    facts = structured.get("journal_facts")
    if not facts or not record.get("input_size"):
        return ""
    selected = {("light", row["id"]) for row in facts["lights"]} | {
        ("vehicle", row["id"]) for row in facts["vehicles"]
    }
    width, height = record["input_size"]
    shapes = []
    for row in structured.get("objects", []):
        if (row["kind"], row["id"]) not in selected:
            continue
        left, top, right, bottom = row["box"]
        label = f"{'L' if row['kind'] == 'light' else 'V'}{row['id']}"
        color = "#ffdf5d" if row["kind"] == "light" else "#5be4ff"
        shapes.append(
            f'<rect x="{left:.2f}" y="{top:.2f}" width="{right - left:.2f}" height="{bottom - top:.2f}" fill="none" stroke="{color}" stroke-width="4"/><text x="{left + 4:.2f}" y="{max(30, top - 9):.2f}">{escape(label)}</text>'
        )
    return f'<svg class="objects" viewBox="0 0 {width} {height}" role="img" aria-label="Detected object numbers">{"".join(shapes)}</svg>'


def write_journal_views(
    directory: Path, records: list[dict], *, quality_profile: dict | None = None
) -> None:
    """Pair each published caption with its saved frame in text and HTML."""
    if quality_profile is None:
        metadata = directory / "metadata.json"
        quality_profile = (
            json.loads(metadata.read_text(encoding="utf-8")).get("pipeline", {})
            if metadata.is_file()
            else {}
        )
    text_entries = ["Scene journal. Frame paths are relative to this folder."]
    cards = []
    for index, record in enumerate(records, 1):
        details = _entry_details(record)
        caption = display_caption(
            record.get("final_caption") or "No caption published."
        )
        frame_path = record.get("frame_path")
        text = [f"Entry {index}."]
        text.extend(f"{label}: {value}." for label, value in details)
        if frame_path:
            text.append(f"Image: {frame_path}")
            url = escape(quote(frame_path, safe="/"), quote=True)
            frame = (
                f'<a class="frame" href="{url}">'
                f'<img src="{url}" alt="Selected frame for entry {index}" '
                f'loading="lazy" decoding="async">{_object_overlay(record)}</a>'
            )
        else:
            frame = '<div class="missing">The frame was not recorded.</div>'
        text.append(caption)
        quality_details = _quality_details(record, quality_profile)
        text.append("Image quality.")
        text.extend(f"{label}: {value}" for label, value in quality_details)
        text_entries.append("\n".join(text))
        description = "".join(
            f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>"
            for label, value in details
        )
        quality_description = "".join(
            f'<div class="{"wide" if label == "Measurements" else "metric"}"><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>'
            for label, value in quality_details
        )
        cards.append(
            f'<article id="entry-{index}">{frame}<section>'
            f'<h2><a href="#entry-{index}">Entry {index}</a></h2>'
            f'<p class="caption">{escape(caption)}</p>'
            f'<div class="quality"><h3>Image quality</h3><dl>{quality_description}</dl></div>'
            f"<dl>{description}</dl></section></article>"
        )
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "journal.txt").write_text(
        "\n\n".join(text_entries) + "\n", encoding="utf-8"
    )
    html = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Scene journal</title>
<style>
body { margin: 0; background: #f2f5f7; color: #162638;
    font: 16px/1.55 system-ui, sans-serif; }
header, main { max-width: 1200px; margin: auto; padding: 24px; }
header h1 { margin: 0; }
header p { margin: 8px 0 0; color: #4c5e70; }
main { padding-top: 0; }
article { display: grid; grid-template-columns: minmax(0, 3fr) minmax(260px, 2fr);
    align-items: start;
    margin-bottom: 24px; background: white; border: 1px solid #d5dfe7;
    border-radius: 12px; overflow: hidden; }
.frame { display: flex; align-items: center; background: #111b26; position: relative; }
.objects { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
.objects text { fill: white; stroke: #111b26; stroke-width: 5;
    paint-order: stroke; font: bold 32px system-ui, sans-serif; }
img { display: block; width: 100%; height: auto; }
section { padding: 24px; }
h2 { margin: 0 0 16px; font-size: 18px; }
a { color: #1b567f; }
h2 a { text-decoration: none; }
.caption { font-size: 20px; white-space: pre-wrap; overflow-wrap: anywhere; }
.quality { border-top: 1px solid #d5dfe7; padding-top: 16px; margin-top: 20px; }
.quality h3 { margin: 0 0 10px; font-size: 17px; }
.quality dl { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px 16px; }
.quality dl div { margin: 0; }
.quality .wide { grid-column: 1 / -1; }
.quality dd { font-variant-numeric: tabular-nums; }
dl { margin-bottom: 0; font-size: 14px; }
dl div { margin-top: 12px; }
dt { font-weight: 600; color: #4c5e70; }
dd { margin: 0; overflow-wrap: anywhere; }
.missing { padding: 24px; color: #4c5e70; }
@media (max-width: 760px) {
    article { grid-template-columns: 1fr; }
    header, main { padding: 16px; }
}
</style>
</head>
<body>
<header><h1>Scene journal</h1>
"""
    html += (
        f"<p>{len(records)} selected observations. Open a frame to view its full size.</p>"
        "<p>Candidate captions have not been factually verified.</p>"
        "<p>Image quality is measured automatically. Normalized sharpness, contrast and mean brightness use a zero to one scale. Dark and bright values show percentages of pixels.</p>"
        + (
            "<p>Image labels L and V identify the numbered lights and vehicles.</p>"
            if any(selected_structure(row).get("journal_facts") for row in records)
            else ""
        )
        + "</header><main>"
        + "\n".join(cards)
        + "</main></body></html>\n"
    )
    (directory / "journal.html").write_text(html, encoding="utf-8")
