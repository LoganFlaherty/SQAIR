from html.parser import HTMLParser

import cv2
import numpy as np

from src.journal_export import (
    save_journal_frame,
    write_journal_views,
)


def test_saved_frame_is_lossless_and_caption_is_safe_in_readable_views(tmp_path):
    directory = tmp_path / "journal images é"
    frame = np.random.default_rng(5037).integers(0, 256, (32, 64, 3), dtype=np.uint8)
    original = frame.copy()
    path = save_journal_frame(directory, frame, 42)
    saved = cv2.imdecode(
        np.frombuffer((directory / path).read_bytes(), dtype=np.uint8), 1
    )
    np.testing.assert_array_equal(frame, original)
    np.testing.assert_array_equal(saved, original)
    caption = 'Red light. <script>alert("test")</script> & cars.'
    records = [
        {
            "frame_index": 42,
            "timestamp_seconds": 1.68,
            "frame_path": path,
            "final_caption": caption,
            "status": "candidate",
            "input_size": [64, 32],
            "small": {
                "structured_output": {
                    "journal_facts": {"lights": [], "vehicles": [{"id": 1}]},
                    "objects": [
                        {"kind": "vehicle", "id": 1, "box": [4, 10, 30, 28]},
                        {"kind": "light", "id": 1, "box": [40, 4, 44, 12]},
                    ],
                }
            },
        },
        {
            "observation_id": "example",
            "timestamp_raw": "1429629751.615789",
            "final_caption": None,
            "status": "abstained",
        },
    ]
    write_journal_views(directory, records)

    class Parser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.frames = []
            self.scripts = []
            self.text = []
            self.boxes = 0

        def handle_starttag(self, tag, attrs):
            if tag == "img":
                self.frames.append(dict(attrs)["src"])
            if tag == "script":
                self.scripts.append(attrs)
            if tag == "rect":
                self.boxes += 1

        def handle_data(self, data):
            self.text.append(data)

    parser = Parser()
    parser.feed((directory / "journal.html").read_text(encoding="utf-8"))
    assert parser.frames == [path]
    assert not parser.scripts
    assert parser.boxes == 1
    assert "V1" in parser.text and "L1" not in parser.text
    assert caption in parser.text
    assert "No caption published." in parser.text
    assert "The frame was not recorded." in parser.text
    text = (directory / "journal.txt").read_text(encoding="utf-8")
    assert path in text and caption in text and "1.68 seconds" in text
    assert "1429629751.615789" in text
