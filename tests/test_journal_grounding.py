import re
from itertools import chain
from types import SimpleNamespace

import pytest
import torch
from transformers import T5Config, T5ForConditionalGeneration

from src.journal_grounding import (
    SLOTS,
    FactGrammar,
    GroundedNetwork,
    fact_segments,
    format_facts,
    objects_from_observation,
    parse_facts,
)


def example_objects():
    return objects_from_observation(
        {
            "traffic_lights": [
                {
                    "class_name": "traffic light",
                    "box": [40, 10, 50, 30],
                    "score": 0.8,
                    "color": "red",
                    "reference_color": "green",
                },
            ],
            "vehicles": [
                {
                    "class_name": "car",
                    "box": [5, 30, 35, 90],
                    "score": 0.9,
                    "lane_label": "Wrong",
                },
                {"class_name": "car", "box": [30, 25, 45, 60], "score": 0.9},
            ],
        }
    )


class Tokenizer:
    eos_token_id = 1

    def __init__(self):
        self.vocabulary = {}

    def encode(self, text, *, add_special_tokens=False):
        tokens = re.findall(r"\w+|[:;]", text)
        return [
            self.vocabulary.setdefault(token, len(self.vocabulary) + 2)
            for token in tokens
        ]


def test_grammar_allows_learned_position_choices_but_blocks_changed_colors_and_ids():
    objects = example_objects()
    tokenizer = Tokenizer()
    grammar = FactGrammar(tokenizer, objects)
    facts = {
        "lights": [{"id": 1, "color": "red"}],
        "vehicles": [
            {"id": 1, "position": "right", "risk": "none", "ahead_of": 0},
            {"id": 2, "position": "left", "risk": "merge", "ahead_of": 1},
        ],
    }
    prefix = [0]
    target = list(
        chain.from_iterable(
            tokenizer.encode(segment) for segment in fact_segments(facts)
        )
    ) + [tokenizer.eos_token_id]
    for token in target:
        assert token in grammar(0, torch.tensor(prefix))
        prefix.append(token)
    start = tokenizer.encode("Lights: 1")
    allowed = grammar(0, torch.tensor([0, *start]))
    assert tokenizer.encode("green")[0] not in allowed
    assert tokenizer.encode("red")[0] in allowed
    assert tokenizer.encode("unknown")[0] in allowed
    text = " ".join(fact_segments(facts))
    assert parse_facts(text, objects) == facts
    assert "1. Right adjacent" in format_facts(facts)
    with pytest.raises(ValueError, match="unsupported"):
        parse_facts(text.replace("1 red;", "1 green;"), objects)
    with pytest.raises(ValueError, match="references"):
        parse_facts(text.replace("2 left", "1 left"), objects)


def test_neural_plan_preserves_object_ids_and_guides_text_without_geometric_rules():
    language = T5ForConditionalGeneration(
        T5Config(
            vocab_size=50,
            d_model=16,
            d_ff=32,
            num_layers=1,
            num_decoder_layers=1,
            num_heads=2,
            d_kv=8,
            decoder_start_token_id=0,
        )
    )
    network = GroundedNetwork(language)
    with torch.no_grad():
        for head in network.fact_heads.values():
            head.weight.zero_()
            head.bias.zero_()
        network.fact_heads["position"].bias[2] = 10
        network.fact_heads["risk"].bias[1] = 8
        network.fact_heads["risk"].bias[2] = 7
        network.fact_heads["ahead"].bias[1] = 6
        network.fact_heads["ahead"].bias[4] = 20
    objects = example_objects()
    encoded = SimpleNamespace(last_hidden_state=torch.zeros(1, 16 + SLOTS, 16))
    plan = network.plan_facts(encoded, objects)
    assert [row["id"] for row in plan["vehicles"]] == [1, 2]
    assert all(
        row["position"] == "front" and row["risk"] == "ram" for row in plan["vehicles"]
    )
    assert [row["ahead_of"] for row in plan["vehicles"]] == [0, 1]
    without_relations = network.plan_facts(encoded, objects, relative_order=False)
    assert all(row["ahead_of"] == 0 for row in without_relations["vehicles"])
    _, evidence = network.plan_facts(encoded, objects, return_evidence=True)
    assert 0 < evidence["score"] < 0.5
    assert evidence["vehicles"][0]["position_probability"] > 0.99
    assert evidence["vehicles"][0]["risk_probability"] < 0.5
    tokenizer = Tokenizer()
    grammar = FactGrammar(
        tokenizer, objects, guidance=without_relations, relative_order=False
    )
    prefix = [0, *tokenizer.encode("Lights: 1 red; Vehicles: 1")]
    allowed = grammar(0, torch.tensor(prefix))
    assert tokenizer.encode("front")[0] in allowed
    assert tokenizer.encode("left")[0] not in allowed
