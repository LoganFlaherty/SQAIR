"""Share model loading helpers and the recorded caption result schema."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import get_ident


@contextmanager
def _without_advisories(logger_name: str, prefixes: tuple[str, ...]) -> Iterator[None]:
    logger = logging.getLogger(logger_name)
    thread_id = get_ident()

    def keep_message(record: logging.LogRecord) -> bool:
        return (
            record.levelno != logging.WARNING
            or record.thread != thread_id
            or not record.getMessage().startswith(prefixes)
        )

    logger.addFilter(keep_message)
    try:
        yield
    finally:
        logger.removeFilter(keep_message)


def _from_pretrained(loader, model_id: str, checkpoint: dict, **kwargs):
    try:
        return loader(model_id, **kwargs, **(checkpoint | {"local_files_only": True}))
    except OSError:
        if checkpoint["local_files_only"]:
            raise
    return loader(model_id, **kwargs, **checkpoint)


@dataclass(frozen=True)
class CaptionResult:
    """Keep serialized caption records compatible with saved study journals."""

    raw_output: str | None = None
    caption: str | None = None
    uncertain_details: tuple[str, ...] = ()
    insufficient_visual_evidence: bool = False
    error: str | None = None
    exhausted: bool = False
    processor_size: tuple[int, int] | None = None
    elapsed_ns: int | None = None
    image_grid_thw: tuple[int, int, int] | None = None
    processor_ns: int | None = None
    generation_ns: int | None = None
    generated_tokens: int | None = None
    token_probability: float | None = None
    support_probability: float | None = None
    uncertainty_source: str = "model_details"
    minimum_support_probability: float = 0.9
    score_ns: int | None = None
    evidence_score: float | None = None
    structured_output: dict | None = None

    @property
    def valid(self) -> bool:
        return self.error is None and self.caption is not None

    @property
    def uncertain(self) -> bool:
        if self.uncertainty_source in {"token_probability", "task_evidence"}:
            return (
                self.support_probability is None
                or self.support_probability < self.minimum_support_probability
                or self.insufficient_visual_evidence
            )
        return bool(self.uncertain_details or self.insufficient_visual_evidence)
