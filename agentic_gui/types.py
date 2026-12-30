"""Core data contracts shared by every predictor, tool and evaluation run.

Coordinate convention (project-wide, no exceptions):
    All boxes and points are ABSOLUTE PIXELS in the ORIGINAL, UNRESIZED image.
    Any resizing, cropping or normalisation is converted back at the boundary of
    the tool that did it -- never carried around in the middle of the pipeline.

Box format is (x1, y1, x2, y2) with x1 <= x2 and y1 <= y2. Datasets that ship
(x, y, w, h) or normalised [0, 1] coordinates are converted in their loader.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

BBox = tuple[float, float, float, float]
Point = tuple[float, float]


@dataclass(frozen=True)
class Sample:
    """One GUI grounding question: a screenshot plus an instruction."""

    sample_id: str
    image_path: str
    instruction: str
    gt_bbox: BBox
    image_size: tuple[int, int]  # (width, height) of the original image
    platform: str = "unknown"  # mobile | desktop | web
    element_type: str = "unknown"  # text | icon
    source: str = "unknown"  # screenspot_v2 | screenspot_pro | osworld_g
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = self.gt_bbox
        if x2 < x1 or y2 < y1:
            raise ValueError(f"{self.sample_id}: malformed gt_bbox {self.gt_bbox}")
        w, h = self.image_size
        if w <= 0 or h <= 0:
            raise ValueError(f"{self.sample_id}: malformed image_size {self.image_size}")

    def to_json_dict(self) -> dict[str, Any]:
        """Flat JSON record. Notebooks hand samples to each other through JSONL files
        instead of importing one another."""
        return {
            "sample_id": self.sample_id,
            "image_path": self.image_path,
            "instruction": self.instruction,
            "gt_bbox": list(self.gt_bbox),
            "image_size": list(self.image_size),
            "platform": self.platform,
            "element_type": self.element_type,
            "source": self.source,
            "meta": self.meta,
        }

    @classmethod
    def from_json_dict(cls, record: dict[str, Any]) -> Sample:
        d = dict(record)
        d["gt_bbox"] = tuple(d["gt_bbox"])
        d["image_size"] = tuple(d["image_size"])
        return cls(**d)

    @property
    def target_area_ratio(self) -> float:
        """Target box area as a fraction of the screenshot. Drives the hardness split."""
        x1, y1, x2, y2 = self.gt_bbox
        w, h = self.image_size
        return ((x2 - x1) * (y2 - y1)) / float(w * h)


@dataclass
class Step:
    """One entry in an agent trace. Logged for every predictor, baseline included."""

    kind: str  # perceive | plan | crop | ocr | verify | answer | error
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class Prediction:
    """What a predictor returns for one sample, plus what it cost to get there."""

    sample_id: str
    point: Point | None  # None = the predictor gave up; scored as incorrect
    stop_reason: str = ""  # verified | max_steps | no_candidate | single_pass | error
    steps: int = 0
    calls: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    trace: list[Step] = field(default_factory=list)


class Predictor(Protocol):
    """The one interface the baseline and the agent both implement."""

    name: str

    def predict(self, sample: Sample) -> Prediction: ...
