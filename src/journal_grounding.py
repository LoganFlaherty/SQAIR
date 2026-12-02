"""Learn object bound journal facts from image regions and detector geometry."""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from torch import nn

from src.captioner import CaptionResult
from src.color_training import STATES, spatial_color_features
from src.experiment import read_json
from src.journal_data import TASK_ID
from src.journal_fusion import (
    FEATURE_DIMENSION,
    GRID_EDGE,
    FusionNetwork,
    base_network,
    load_image_encoder,
    scene_features,
)

VERSION = "object_geometry_regions_and_fact_losses_v1"
OBJECT_LIMIT = 12
SLOTS = OBJECT_LIMIT * 2
LIGHT_LIMIT = 3
VEHICLE_LIMIT = 4
MAX_TOKENS = 64
GEOMETRY_DIMENSION = 24
CROP_DIMENSION = FEATURE_DIMENSION + 248
CLASSES = ("car", "bus", "truck", "motorbike", "motorcycle", "bicycle")
POSITIONS = ("left", "right", "front", "center")
RISKS = ("none", "merge", "ram", "proximity")
POSITION_RISKS = {
    "left": ("none", "merge"),
    "right": ("none", "merge"),
    "front": ("none", "ram"),
    "center": ("none", "proximity"),
}
POSITION_LABELS = {
    "Left adjacent": "left",
    "Right adjacent": "right",
    "In front": "front",
    "Alignment unclear": "center",
    "Centre, alignment unclear": "center",
}
DISPLAY_POSITIONS = {
    "left": "Left adjacent",
    "right": "Right adjacent",
    "front": "In front",
    "center": "Alignment unclear",
}


def objects_from_observation(observation: dict) -> list[dict]:
    """Retain predicted fields only and assign stable observation local IDs."""
    objects = []
    for key, kind in (("traffic_lights", "light"), ("vehicles", "vehicle")):
        rows = sorted(
            observation[key],
            key=lambda row: (
                kind == "light" and row.get("color", "unknown") == "unknown",
                -row["box"][3],
                -row["score"],
            ),
        )[:OBJECT_LIMIT]
        for number, row in enumerate(rows, 1):
            objects.append(
                {
                    "kind": kind,
                    "id": number,
                    "class_name": row["class_name"],
                    "score": row["score"],
                    "box": list(row["box"]),
                    "color": row.get("color", "unknown")
                    if kind == "light"
                    else "unknown",
                }
            )
    return objects


def object_geometry(objects: list[dict], size: tuple[int, int]) -> np.ndarray:
    width, height = size
    features = np.zeros((SLOTS, GEOMETRY_DIMENSION), dtype=np.float32)
    for index, row in enumerate(objects):
        left, top, right, bottom = np.clip(
            np.asarray(row["box"]) / (width, height, width, height), 0, 1
        )
        features[index, :10] = (
            left,
            top,
            right,
            bottom,
            right - left,
            bottom - top,
            (left + right) / 2,
            (top + bottom) / 2,
            (right - left) * (bottom - top),
            row["score"],
        )
        features[index, 10 + (row["kind"] == "vehicle")] = 1
        features[index, 12 + STATES.index(row["color"])] = 1
        if row["class_name"] in CLASSES:
            features[index, 18 + CLASSES.index(row["class_name"])] = 1
    return features


def object_features(encoder, rgb, objects, *, memory_format="contiguous"):
    """Encode original image crops without boxes or annotation overlays."""
    result = np.zeros((SLOTS, CROP_DIMENSION), dtype=np.float32)
    if not objects:
        return torch.from_numpy(result)
    height, width = rgb.shape[:2]
    crops = []
    for row in objects:
        left, top, right, bottom = row["box"]
        left, top = max(0, math.floor(left)), max(0, math.floor(top))
        right, bottom = min(width, math.ceil(right)), min(height, math.ceil(bottom))
        if right <= left or bottom <= top:
            raise ValueError("Object crops must have a positive image area.")
        crops.append(rgb[top:bottom, left:right])
    pixels = torch.from_numpy(
        np.stack(
            [
                np.asarray(
                    Image.fromarray(crop).resize((64, 64), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                ).transpose(2, 0, 1)
                / 127.5
                - 1
                for crop in crops
            ]
        )
    )
    if memory_format == "channels_last":
        pixels = pixels.contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        encoded = encoder(pixel_values=pixels).pooler_output.float().numpy()
    result[: len(objects), :FEATURE_DIMENSION] = encoded
    for index, (row, crop) in enumerate(zip(objects, crops, strict=True)):
        if row["kind"] == "light":
            result[index, FEATURE_DIMENSION:] = spatial_color_features(crop)
    return torch.from_numpy(result)


def object_prompt(objects: list[dict]) -> str:
    words = ["Journal the numbered lights and nearby vehicles."]
    for row in objects:
        label = row["color"] if row["kind"] == "light" else row["class_name"]
        words.append(f"{row['kind']} {row['id']} {label}.")
    return " ".join(words)


def selected_objects(objects: list[dict]) -> list[dict]:
    return [
        row
        for row in objects
        if row["id"] <= (LIGHT_LIMIT if row["kind"] == "light" else VEHICLE_LIMIT)
    ]


def fact_segments(facts: dict) -> list[str]:
    segments = ["Lights:"]
    segments.extend(f"{row['id']} {row['color']};" for row in facts["lights"])
    segments.append("Vehicles:")
    segments.extend(
        f"{row['id']} {row['position']} {row['risk']} {row['ahead_of']};"
        for row in facts["vehicles"]
    )
    return segments


class FactGrammar:
    """Constrain syntax and object references while the model chooses map facts."""

    def __init__(self, tokenizer, objects, *, guidance=None, relative_order=True):
        segments = [["Lights:"]]
        for row in selected_objects(objects):
            if row["kind"] == "light":
                colors = dict.fromkeys((row["color"], "unknown"))
                segments.append([f"{row['id']} {color};" for color in colors])
        segments.append(["Vehicles:"])
        guided = {row["id"]: row for row in guidance["vehicles"]} if guidance else {}
        for row in selected_objects(objects):
            if row["kind"] != "vehicle":
                continue
            if row["id"] in guided:
                fact = guided[row["id"]]
                segments.append(
                    [
                        f"{row['id']} {fact['position']} {fact['risk']} {fact['ahead_of']};"
                    ]
                )
                continue
            choices = []
            for position, risk, ahead in itertools.product(
                POSITIONS, RISKS, range(row["id"]) if relative_order else (0,)
            ):
                if risk not in POSITION_RISKS[position]:
                    continue
                choices.append(f"{row['id']} {position} {risk} {ahead};")
            segments.append(choices)
        self.nodes = [{}]
        self.next_root = {}
        root = 0
        for alternatives in segments:
            terminals = []
            for text in alternatives:
                node = root
                for token in tokenizer.encode(text, add_special_tokens=False):
                    if token not in self.nodes[node]:
                        self.nodes[node][token] = len(self.nodes)
                        self.nodes.append({})
                    node = self.nodes[node][token]
                terminals.append(node)
            root = len(self.nodes)
            self.nodes.append({})
            for node in terminals:
                self.next_root[node] = root
        self.nodes[root][tokenizer.eos_token_id] = len(self.nodes)
        self.nodes.append({})
        self.cache = {(): frozenset((0,))}

    def states(self, prefix):
        if prefix not in self.cache:
            previous = self.states(prefix[:-1])
            states = {
                self.nodes[node][prefix[-1]]
                for node in previous
                if prefix[-1] in self.nodes[node]
            }
            states.update(
                self.next_root[node] for node in tuple(states) if node in self.next_root
            )
            self.cache[prefix] = frozenset(states)
        return self.cache[prefix]

    def __call__(self, batch_id, input_ids):
        prefix = tuple(input_ids.tolist()[1:])
        return sorted(
            {token for node in self.states(prefix) for token in self.nodes[node]}
        )


def parse_facts(text: str, objects: list[dict]) -> dict:
    match = re.fullmatch(r"\s*Lights\s*:(.*?)Vehicles\s*:(.*?)\s*", text, re.DOTALL)
    if match is None:
        raise ValueError("The generated journal has an invalid fact schema.")
    result = {"lights": [], "vehicles": []}
    for section, key in zip(match.groups(), result, strict=True):
        for clause in section.split(";"):
            if not clause.strip():
                continue
            fields = clause.split()
            if key == "lights" and len(fields) == 2:
                result[key].append({"id": int(fields[0]), "color": fields[1]})
            elif key == "vehicles" and len(fields) == 4:
                result[key].append(
                    {
                        "id": int(fields[0]),
                        "position": fields[1],
                        "risk": fields[2],
                        "ahead_of": int(fields[3]),
                    }
                )
            else:
                raise ValueError("The generated journal has an invalid object clause.")
    expected = selected_objects(objects)
    for kind, key in (("light", "lights"), ("vehicle", "vehicles")):
        sources = [row for row in expected if row["kind"] == kind]
        if [row["id"] for row in result[key]] != [row["id"] for row in sources]:
            raise ValueError("The generated journal changed its object references.")
        for row, source in zip(result[key], sources, strict=True):
            if kind == "light":
                valid = row["color"] in {source["color"], "unknown"}
            else:
                valid = (
                    row["position"] in POSITIONS
                    and row["risk"] in POSITION_RISKS[row["position"]]
                    and 0 <= row["ahead_of"] < row["id"]
                )
            if not valid:
                raise ValueError(
                    "The generated journal contains unsupported object fields."
                )
    return result


def format_facts(facts: dict) -> str:
    lines = ["Traffic lights:"]
    for row in facts["lights"]:
        color = (
            "Unresolved"
            if row["color"] == "unknown"
            else row["color"].replace("_", " and ").capitalize()
        )
        lines.append(f"{row['id']}. {color}")
    if not facts["lights"]:
        lines.append("No resolved signal detections.")
    lines.append("\nNearby Vehicle Map:")
    for row in facts["vehicles"]:
        words = [DISPLAY_POSITIONS[row["position"]]]
        if row["risk"] != "none":
            words.append(f"{row['risk']} risk")
        if row["ahead_of"]:
            words.append(f"in front of vehicle {row['ahead_of']}")
        lines.append(f"{row['id']}. {'; '.join(words)}")
    if not facts["vehicles"]:
        lines.append("No retained vehicle detections.")
    return "\n".join(lines)


class GroundedNetwork(FusionNetwork):
    def __init__(self, language):
        super().__init__(language)
        dimension = language.config.d_model
        self.geometry_projection = nn.Sequential(
            nn.Linear(GEOMETRY_DIMENSION, dimension),
            nn.GELU(),
            nn.Linear(dimension, dimension),
            nn.LayerNorm(dimension),
        )
        self.crop_projection = nn.Sequential(
            nn.Linear(CROP_DIMENSION, dimension), nn.LayerNorm(dimension)
        )
        self.object_positions = nn.Parameter(torch.zeros(1, SLOTS, dimension))
        self.fact_heads = nn.ModuleDict(
            {
                name: nn.Linear(dimension, count)
                for name, count in (
                    ("color", len(STATES)),
                    ("position", len(POSITIONS)),
                    ("risk", len(RISKS)),
                    ("ahead", VEHICLE_LIMIT + 1),
                )
            }
        )

    def encoder_inputs(
        self, features, input_ids, attention_mask, crops, geometry, object_mask
    ):
        values = super().encoder_inputs(features, input_ids, attention_mask)
        objects = (
            self.geometry_projection(geometry)
            + self.crop_projection(crops)
            + self.object_positions
        )
        edge = GRID_EDGE * GRID_EDGE
        values["inputs_embeds"] = torch.cat(
            (
                values["inputs_embeds"][:, :edge],
                objects,
                values["inputs_embeds"][:, edge:],
            ),
            dim=1,
        )
        values["attention_mask"] = torch.cat(
            (
                values["attention_mask"][:, :edge],
                object_mask,
                values["attention_mask"][:, edge:],
            ),
            dim=1,
        )
        return values

    def forward(self, *, labels, fact_labels, **inputs):
        encoded_inputs = self.encoder_inputs(**inputs)
        encoded = self.language.encoder(**encoded_inputs, return_dict=True)
        output = self.language(
            encoder_outputs=encoded,
            attention_mask=encoded_inputs["attention_mask"],
            labels=labels,
            use_cache=False,
        )
        edge = GRID_EDGE * GRID_EDGE
        hidden = encoded.last_hidden_state[:, edge : edge + SLOTS]
        logits = {name: head(hidden) for name, head in self.fact_heads.items()}
        losses = [
            nn.functional.cross_entropy(
                logits[name].flatten(0, 1), target.flatten(), ignore_index=-100
            )
            for name, target in fact_labels.items()
            if (target != -100).any()
        ]
        fact_loss = torch.stack(losses).mean() if losses else output.loss * 0
        return SimpleNamespace(
            loss=output.loss + fact_loss,
            language_loss=output.loss,
            fact_loss=fact_loss,
            fact_logits=logits,
        )

    @torch.no_grad()
    def plan_facts(
        self, encoded, objects, *, relative_order=True, return_evidence=False
    ):
        """Select compatible fact labels from the trained object heads."""
        edge = GRID_EDGE * GRID_EDGE
        hidden = encoded.last_hidden_state[:, edge : edge + SLOTS]
        logits = {name: head(hidden)[0] for name, head in self.fact_heads.items()}
        facts = {"lights": [], "vehicles": []}
        evidence = []
        pairs = [
            (position, risk)
            for position in POSITIONS
            for risk in POSITION_RISKS[position]
        ]
        for index, row in enumerate(objects):
            if row["kind"] != "vehicle" or row["id"] > VEHICLE_LIMIT:
                continue
            position_scores = logits["position"][index].log_softmax(-1)
            risk_scores = logits["risk"][index].log_softmax(-1)
            scores = torch.stack(
                [
                    position_scores[POSITIONS.index(position)]
                    + risk_scores[RISKS.index(risk)]
                    for position, risk in pairs
                ]
            )
            position, risk = pairs[int(scores.argmax())]
            ahead = (
                int(logits["ahead"][index, : row["id"]].argmax())
                if relative_order
                else 0
            )
            facts["vehicles"].append(
                {"id": row["id"], "position": position, "risk": risk, "ahead_of": ahead}
            )
            evidence.append(
                {
                    "id": row["id"],
                    "position": position,
                    "risk": risk,
                    "position_probability": float(
                        position_scores[POSITIONS.index(position)].exp()
                    ),
                    "risk_probability": float(risk_scores[RISKS.index(risk)].exp()),
                    "compatible_pair_probability": float(scores.softmax(-1).max()),
                    "position_probabilities": dict(
                        zip(POSITIONS, position_scores.exp().tolist(), strict=True)
                    ),
                }
            )
        confidence = min(
            (
                min(row["position_probability"], row["risk_probability"])
                for row in evidence
            ),
            default=None,
        )
        details = {
            "score": confidence,
            "vehicles": evidence,
            "meaning": "Minimum selected position and proximity flag probability before text constraints. This is an uncalibrated routing proxy, not factual acceptance.",
        }
        return (facts, details) if return_evidence else facts


def grounded_network(**options):
    original, tokenizer = base_network(decoder_layers=2, **options)
    return GroundedNetwork(original.language), tokenizer


@dataclass(frozen=True)
class GroundedObservation:
    features: torch.Tensor
    crops: torch.Tensor
    geometry: torch.Tensor
    mask: torch.Tensor
    objects: list[dict]


class GroundedJournalModel:
    feature_version = VERSION

    def __init__(
        self,
        directory: Path,
        *,
        image_encoder=None,
        memory_format="channels_last",
        fact_guidance=True,
        relative_order=False,
    ):
        if (
            memory_format not in {"contiguous", "channels_last"}
            or type(fact_guidance) is not bool
            or type(relative_order) is not bool
        ):
            raise ValueError(
                "Choose supported image memory and factual decoding settings."
            )
        self.fact_guidance = fact_guidance
        self.relative_order = relative_order
        self.profile = read_json(directory / "model.json")
        if (
            self.profile.get("task_id") != TASK_ID
            or self.profile.get("feature_version") != VERSION
            or self.profile.get("completed_steps", 0) < 1
        ):
            raise ValueError("Use a trained object grounded journal model.")
        weights = directory / "network.pt"
        if (
            hashlib.sha256(weights.read_bytes()).hexdigest()
            != self.profile["weights_sha256"]
        ):
            raise ValueError("The grounded journal weights changed.")
        network, self.tokenizer = grounded_network(
            pretrained=False, **self.profile.get("language_model", {})
        )
        network.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
        self.parameter_count = sum(
            parameter.numel() for parameter in network.parameters()
        )
        self.network = torch.ao.quantization.quantize_dynamic(
            network.eval(), {nn.Linear}, dtype=torch.qint8
        )
        self.image_encoder = (
            image_encoder if image_encoder is not None else load_image_encoder()
        )
        self.memory_format = memory_format
        if memory_format == "channels_last":
            self.image_encoder.to(memory_format=torch.channels_last)

    def metadata(self):
        return {
            "backend": "object_grounded_neural_journal",
            "model": self.profile,
            "quantization": "dynamic_qint8_linear",
            "architecture": {
                "parameters": self.parameter_count,
                "encoder_layers": self.network.language.config.num_layers,
                "decoder_layers": self.network.language.config.num_decoder_layers,
                "model_dimension": self.network.language.config.d_model,
            },
            "inputs": "Original scene pixels, original object crops and filtered predicted geometry. Annotation targets are excluded.",
            "fact_supervision": "Color, position, proximity flag and relative vehicle order.",
            "output": "The trained object heads select map facts. Text decoding preserves those predictions under a syntax and reference grammar and chooses whether to report each predicted light color or unknown. Display code formats the decoded facts. No geometric lane or risk rules run during inference.",
            "fact_guidance": self.fact_guidance,
            "relative_order_enabled": self.relative_order,
            "planning": "Trained object heads choose compatible positions, size flags and relative order. These learned predictions constrain text decoding when factual guidance is enabled.",
            "light_limit": LIGHT_LIMIT,
            "vehicle_limit": VEHICLE_LIMIT,
        }

    def generate_observation(self, rgb, observation, *, deadline_ns):
        started = perf_counter_ns()
        prepared = self.prepare_observation(rgb, observation)
        return self.generate_prepared(
            prepared, deadline_ns=deadline_ns, started_ns=started
        )

    def prepare_observation(self, rgb, observation):
        objects = objects_from_observation(observation)
        features = scene_features(
            self.image_encoder, [rgb], memory_format=self.memory_format
        )
        crops = object_features(
            self.image_encoder, rgb, objects, memory_format=self.memory_format
        ).unsqueeze(0)
        geometry = torch.from_numpy(
            object_geometry(objects, (rgb.shape[1], rgb.shape[0]))
        ).unsqueeze(0)
        mask = torch.tensor([[1] * len(objects) + [0] * (SLOTS - len(objects))])
        return GroundedObservation(features, crops, geometry, mask, objects)

    def generate_prepared(self, prepared, *, deadline_ns, started_ns=None):
        return self.generate_features(
            prepared.features,
            prepared.crops,
            prepared.geometry,
            prepared.mask,
            prepared.objects,
            deadline_ns=deadline_ns,
            started_ns=started_ns,
        )

    def generate_features(
        self, features, crops, geometry, mask, objects, *, deadline_ns, started_ns=None
    ):
        started = perf_counter_ns() if started_ns is None else started_ns
        inputs = self.tokenizer(object_prompt(objects), return_tensors="pt")
        with torch.inference_mode():
            values = self.network.encoder_inputs(
                features,
                inputs.input_ids,
                inputs.attention_mask,
                crops,
                geometry,
                mask,
            )
            encoded = self.network.language.encoder(**values, return_dict=True)
            plan, evidence = self.network.plan_facts(
                encoded,
                objects,
                relative_order=self.relative_order,
                return_evidence=True,
            )
            guidance = plan if self.fact_guidance else None
            grammar = FactGrammar(
                self.tokenizer,
                objects,
                guidance=guidance,
                relative_order=self.relative_order,
            )
            prepared = perf_counter_ns()
            if prepared >= deadline_ns:
                return CaptionResult(
                    error="Object image features exceeded the generation deadline."
                )
            output = self.network.language.generate(
                encoder_outputs=encoded,
                attention_mask=values["attention_mask"],
                do_sample=False,
                num_beams=1,
                max_new_tokens=MAX_TOKENS,
                max_time=(deadline_ns - prepared) / 1e9,
                forced_eos_token_id=None,
                prefix_allowed_tokens_fn=grammar,
                return_dict_in_generate=True,
                output_scores=True,
            )
        tokens = output.sequences[0, 1:].tolist()
        text = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        complete = bool(
            tokens
            and tokens[-1] == self.tokenizer.eos_token_id
            and perf_counter_ns() < deadline_ns
        )
        facts = None
        error = None
        if complete:
            try:
                facts = parse_facts(text, objects)
            except ValueError as failure:
                error = str(failure)
        else:
            error = "The grounded journal did not finish within its generation limit."
        return CaptionResult(
            raw_output=text,
            caption=format_facts(facts) if facts is not None else None,
            structured_output={
                "journal_facts": facts,
                "objects": objects,
                "fact_evidence": evidence,
            }
            if facts is not None
            else None,
            error=error,
            exhausted=not complete,
            uncertainty_source="uncalibrated_fact_probability",
            evidence_score=evidence["score"],
            generated_tokens=len(tokens),
            processor_ns=prepared - started,
            generation_ns=perf_counter_ns() - prepared,
            elapsed_ns=perf_counter_ns() - started,
        )
