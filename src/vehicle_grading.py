"""Measure agreement with the automatic vehicle supervision used for training."""

from __future__ import annotations

from collections import Counter

from src.journal_export import selected_structure
from src.journal_grounded_training import _matches, aligned_targets
from src.journal_grounding import (
    POSITIONS,
    RISKS,
    VEHICLE_LIMIT,
    objects_from_observation,
)
from src.nearby_map import SOURCE, build_nearby_map

FIELDS = ("position", "risk", "ahead_of")
MEANING = (
    "Agreement with automatic training annotations on the saved detector boxes. "
    "This checks learned vehicle descriptions against the geometry teacher. "
    "It does not independently verify detection, traffic flow or collision risk."
)


def vehicle_check(record, size, settings):
    """Regenerate frozen training targets without changing predictions or inputs."""
    perception = record.get("perception")
    published = bool(record.get("final_caption")) and not record.get("deadline_missed")
    structure = selected_structure(record)
    predictions = (
        (structure.get("journal_facts") or {}).get("vehicles", []) if published else []
    )
    predicted = {row["id"]: row for row in predictions}
    if len(predicted) != len(predictions):
        raise ValueError("A saved journal repeats a vehicle identity.")
    if perception is None:
        return {
            "status": "perception_unavailable",
            "source": SOURCE,
            "expected": [],
            "published": predictions,
            "comparisons": [],
            "unscored_vehicle_ids": sorted(predicted),
            "unexpected_vehicle_ids": [],
            "independent_reference_available": False,
        }
    width, height = size
    objects = [
        row for row in objects_from_observation(perception) if row["kind"] == "vehicle"
    ]
    identities = {row["id"]: row for row in objects}
    for row in structure.get("objects", []):
        if row["kind"] == "vehicle" and (
            row["id"] not in identities
            or row["box"] != identities[row["id"]]["box"]
            or row["class_name"] != identities[row["id"]]["class_name"]
        ):
            raise ValueError("Saved vehicle identities differ from the detector input.")
    annotation = build_nearby_map(perception["vehicles"], tuple(size), settings)
    normalized = [
        {
            **row,
            "normalized_box": [
                value / bound
                for value, bound in zip(
                    row["box"], (width, height, width, height), strict=True
                )
            ],
        }
        for row in objects
    ]
    matched = _matches(normalized, annotation["entries"], kind="vehicle", threshold=0.5)
    targets, _, _ = aligned_targets(
        {
            "input_size": size,
            "traffic_light_annotations": [],
            "vehicle_annotations": annotation,
        },
        [row for index, row in enumerate(objects) if index in matched],
    )
    expected = targets["vehicles"]
    scorable_ids = {row["id"] for row in expected}
    unscored = sorted(
        row["id"]
        for row in objects
        if row["id"] <= VEHICLE_LIMIT and row["id"] not in scorable_ids
    )
    unexpected = sorted(
        set(predicted)
        - {identity for identity in identities if identity <= VEHICLE_LIMIT}
    )
    comparisons = []
    for target in expected:
        actual = predicted.get(target["id"])
        comparisons.append(
            {
                "id": target["id"],
                "expected": target,
                "published": actual,
                "matches": {
                    field: actual is not None and actual.get(field) == target[field]
                    for field in FIELDS
                },
            }
        )
    if not published:
        status = "abstained"
    elif not expected:
        status = "unscored" if unscored or unexpected else "no_vehicle_targets"
    elif any(not all(row["matches"].values()) for row in comparisons) or unexpected:
        status = "disagrees"
    elif unscored:
        status = "partly_scored"
    else:
        status = "agrees"
    return {
        "status": status,
        "source": SOURCE,
        "expected": expected,
        "published": predictions,
        "comparisons": comparisons,
        "unscored_vehicle_ids": unscored,
        "unexpected_vehicle_ids": unexpected,
        "independent_reference_available": False,
    }


def summarize_vehicle_checks(checks):
    comparisons = [row for check in checks for row in check["comparisons"]]
    total = len(comparisons)
    compared = sum(row["published"] is not None for row in comparisons)
    fields = {}
    for name, required in (
        *((field, (field,)) for field in FIELDS),
        ("position_and_risk", ("position", "risk")),
        ("all_vehicle_fields", FIELDS),
    ):
        correct = sum(
            all(row["matches"][field] for field in required) for row in comparisons
        )
        fields[name] = {
            "matching": correct,
            "compared": compared,
            "targets": total,
            "published_agreement": correct / compared if compared else None,
            "matching_over_all_targets": correct / total if total else None,
        }
    confusion = {}
    for field, labels in (("position", POSITIONS), ("risk", RISKS)):
        counts = {
            label: dict.fromkeys((*labels, "missing", "invalid"), 0) for label in labels
        }
        for row in comparisons:
            actual = row["published"]
            value = actual.get(field, "invalid") if actual else "missing"
            if value not in labels and value != "missing":
                value = "invalid"
            counts[row["expected"][field]][value] += 1
        confusion[field] = counts
    relations = [row for row in comparisons if row["expected"]["ahead_of"]]
    reported_relations = [
        row
        for row in comparisons
        if row["published"] and row["published"].get("ahead_of")
    ]
    matching_relations = sum(row["matches"]["ahead_of"] for row in relations)
    flags = [row for row in comparisons if row["expected"]["risk"] != "none"]
    reported_flags = [
        row
        for row in comparisons
        if row["published"] and row["published"].get("risk") not in (None, "none")
    ]
    matching_flags = sum(row["matches"]["risk"] for row in flags)
    return {
        "attempts": len(checks),
        "target_vehicles": total,
        "compared_vehicles": compared,
        "missing_vehicle_clauses": total - compared,
        "vehicle_clause_coverage": compared / total if total else None,
        "unscored_vehicle_instances": sum(
            len(check["unscored_vehicle_ids"]) for check in checks
        ),
        "unexpected_vehicle_instances": sum(
            len(check["unexpected_vehicle_ids"]) for check in checks
        ),
        "status_counts": dict(Counter(check["status"] for check in checks)),
        "fields": fields,
        "confusion": confusion,
        "relative_order": {
            "expected_relations": len(relations),
            "reported_scorable_relations": len(reported_relations),
            "matching_relations": matching_relations,
            "precision": matching_relations / len(reported_relations)
            if reported_relations
            else None,
            "recall": matching_relations / len(relations) if relations else None,
        },
        "size_flags": {
            "expected_flags": len(flags),
            "reported_scorable_flags": len(reported_flags),
            "matching_flags": matching_flags,
            "precision": matching_flags / len(reported_flags)
            if reported_flags
            else None,
            "recall": matching_flags / len(flags) if flags else None,
        },
        "meaning": MEANING,
        "vehicle_factual_accuracy": None,
    }


def vehicle_result_rows(summaries, labels):
    def percentage(value):
        return f"{value * 100:.2f}" if value is not None else "Unavailable"

    return [
        [
            labels[policy],
            str(summary["target_vehicles"]),
            str(summary["compared_vehicles"]),
            *(
                percentage(summary["fields"][field]["published_agreement"])
                for field in ("position", "risk", "ahead_of", "position_and_risk")
            ),
            percentage(summary["vehicle_clause_coverage"]),
        ]
        for policy, summary in summaries.items()
    ]


def render_vehicle_results(summaries, output, labels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    figure, axis = plt.subplots(figsize=(14, 4.5))
    axis.axis("off")
    table = axis.table(
        cellText=vehicle_result_rows(summaries, labels),
        colLabels=[
            "Policy",
            "Scorable\nclauses",
            "Compared\nclauses",
            "Position\nagreement %",
            "Size flag\nagreement %",
            "Ahead field\nagreement %",
            "Position and\nflag %",
            "Clause\ncoverage %",
        ],
        loc="center",
        cellLoc="center",
        colWidths=[0.25] + [0.75 / 7] * 7,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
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
        "Vehicle agreement with automatic training annotations",
        x=0.03,
        ha="left",
        fontsize=17,
        weight="bold",
    )
    figure.text(
        0.03,
        0.83,
        "50 unique scenes, four repetitions. Counts include repeated clauses. Agreement scores published scorable clauses.",
        fontsize=10,
    )
    figure.text(
        0.03,
        0.07,
        "Coverage retains withheld clauses. Unscored boxes are excluded. This is teacher agreement, not independent vehicle accuracy.",
        fontsize=9,
    )
    figure.text(
        0.03,
        0.02,
        "The ahead field includes zero for no relation. Positive relation recall is shown separately in the graph.",
        fontsize=9,
    )
    figure.subplots_adjust(left=0.03, right=0.97, top=0.79, bottom=0.13)
    figure.savefig(output / "vehicle_agreement_table.png", dpi=220, bbox_inches="tight")
    plt.close(figure)
    figure, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    policies = list(summaries)
    positions = np.arange(len(policies))
    for index, (field, label, color) in enumerate(
        (
            ("position", "Position", "#259789"),
            ("risk", "Size flag", "#d3953d"),
            ("position_and_risk", "Position and size flag", "#526d9a"),
        )
    ):
        values = [
            summaries[policy]["fields"][field]["published_agreement"]
            for policy in policies
        ]
        axes[0].bar(
            positions + (index - 1) * 0.24,
            [value * 100 if value is not None else np.nan for value in values],
            width=0.24,
            color=color,
            label=label,
        )
    for index, (key, label, color) in enumerate(
        (
            ("coverage", "Vehicle clause coverage", "#526d9a"),
            ("relations", "Positive relation recall", "#d3953d"),
        )
    ):
        values = [
            summaries[policy]["vehicle_clause_coverage"]
            if key == "coverage"
            else summaries[policy]["relative_order"]["recall"]
            for policy in policies
        ]
        axes[1].bar(
            positions + (index - 0.5) * 0.32,
            [value * 100 if value is not None else np.nan for value in values],
            width=0.32,
            color=color,
            label=label,
        )
    for axis in axes:
        axis.set_ylim(0, 108)
        axis.set_ylabel("Percent")
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=3,
            frameon=False,
            fontsize=9,
        )
        for container in axis.containers:
            axis.bar_label(container, fmt="%.1f", padding=2, fontsize=8)
    axes[1].set_xticks(positions, [labels[policy] for policy in policies])
    figure.suptitle(
        "Vehicle agreement with the geometry teacher", fontsize=17, weight="bold"
    )
    figure.text(
        0.03,
        0.025,
        "50 scenes, four repetitions. Upper panel scores published scorable clauses.\nLower panel retains withholding and separates positive relations from the common zero relation.",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.08, 1, 0.96), h_pad=3)
    figure.savefig(output / "vehicle_agreement_graph.png", dpi=220, bbox_inches="tight")
    plt.close(figure)
