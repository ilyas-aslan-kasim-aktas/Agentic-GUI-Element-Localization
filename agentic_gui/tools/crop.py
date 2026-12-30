"""Crop, zoom and coordinate mapping -- the agent's eyes.

Every number the agent reports must end up in ORIGINAL image pixels, but the model
only ever sees rendered crops. This module owns that translation, and it is the one
place allowed to know about it.

A `Region` carries both halves of the story: which rectangle of the original image was
taken, and at what pixel size it was handed to the model. Scale is derived from those
two, never stored separately, so a rounded render size can never drift out of step with
the mapping maths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from PIL import Image

from agentic_gui.types import BBox, Point


@dataclass(frozen=True)
class Region:
    """A rectangle of the original image, as rendered for the model."""

    box: BBox  # (x1, y1, x2, y2) in ORIGINAL image pixels
    size: tuple[int, int]  # (width, height) actually handed to the model

    def __post_init__(self) -> None:
        if self.box[2] <= self.box[0] or self.box[3] <= self.box[1]:
            raise ValueError(f"degenerate region box {self.box}")
        if self.size[0] <= 0 or self.size[1] <= 0:
            raise ValueError(f"degenerate region size {self.size}")

    @property
    def width(self) -> float:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]

    @property
    def scale_x(self) -> float:
        return self.size[0] / self.width

    @property
    def scale_y(self) -> float:
        return self.size[1] / self.height

    @property
    def zoom(self) -> float:
        """How much bigger the model sees it than life. >1 means magnified."""
        return (self.scale_x + self.scale_y) / 2

    def contains(self, point: Point) -> bool:
        x, y = point
        return self.box[0] <= x <= self.box[2] and self.box[1] <= y <= self.box[3]


def clamp_box(box: BBox, image_size: tuple[int, int]) -> BBox:
    """Pull a box inside the image. Datasets and models both produce boxes that spill."""
    width, height = image_size
    x1, y1, x2, y2 = box
    return (
        min(max(x1, 0.0), width),
        min(max(y1, 0.0), height),
        min(max(x2, 0.0), width),
        min(max(y2, 0.0), height),
    )


def to_local(point: Point, region: Region) -> Point:
    """Original image pixels -> pixels inside the rendered crop."""
    x, y = point
    return ((x - region.box[0]) * region.scale_x, (y - region.box[1]) * region.scale_y)


def to_global(point: Point, region: Region) -> Point:
    """Pixels inside the rendered crop -> original image pixels.

    This is the function that decides whether the agent's answer is right, so it is
    the one worth staring at in review.
    """
    x, y = point
    return (region.box[0] + x / region.scale_x, region.box[1] + y / region.scale_y)


def region_around(
    point: Point,
    radius: float,
    image_size: tuple[int, int],
) -> BBox:
    """A square window centred on a point, pulled inside the image.

    Used by the verifier: look closely at where we think we are about to click.
    """
    x, y = point
    return clamp_box((x - radius, y - radius, x + radius, y + radius), image_size)


def pad_box(box: BBox, ratio: float, image_size: tuple[int, int]) -> BBox:
    """Grow a box by a fraction of its own size, for context around a candidate."""
    x1, y1, x2, y2 = box
    pad_x = (x2 - x1) * ratio
    pad_y = (y2 - y1) * ratio
    return clamp_box((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), image_size)


def grid_regions(
    image_size: tuple[int, int],
    rows: int = 2,
    cols: int = 2,
    overlap: float = 0.2,
) -> list[BBox]:
    """Split the screen into overlapping cells for a coarse first pass.

    Overlap is not decoration. With abutting cells, any element sitting on a cell
    boundary is cut in half in every cell and becomes unrecognisable. With an overlap
    of `overlap`, every element narrower than `overlap x cell width` is guaranteed to
    appear whole in at least one cell (see tests).
    """
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be >= 1")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0, 1)")

    width, height = image_size
    cell_w = width / (cols - (cols - 1) * overlap) if cols > 1 else float(width)
    cell_h = height / (rows - (rows - 1) * overlap) if rows > 1 else float(height)
    step_x = cell_w * (1.0 - overlap)
    step_y = cell_h * (1.0 - overlap)

    boxes: list[BBox] = []
    for row in range(rows):
        for col in range(cols):
            x1 = col * step_x
            y1 = row * step_y
            boxes.append(clamp_box((x1, y1, x1 + cell_w, y1 + cell_h), image_size))
    return boxes


def render_region(
    image: Image.Image,
    box: BBox,
    max_pixels: int = 1_000_000,
    min_pixels: int = 0,
    max_upscale: float = 4.0,
) -> tuple[Image.Image, Region]:
    """Crop `box` out of `image` and resize it to something the model will accept.

    `max_pixels` is the model's input budget: anything larger is shrunk.
    `min_pixels` magnifies a small crop so a tiny target is not a handful of pixels
    by the time the model sees it -- this is the "zoom" half of the agent's loop.
    `max_upscale` stops us from inventing detail that is not there.

    Returns the rendered image and the Region describing how to map back.
    """
    box = clamp_box(box, image.size)
    x1, y1, x2, y2 = box
    if x2 - x1 < 1 or y2 - y1 < 1:
        raise ValueError(f"region too small to render: {box}")

    crop = image.crop((int(x1), int(y1), max(int(x1) + 1, int(x2)), max(int(y1) + 1, int(y2))))
    crop_w, crop_h = crop.size
    pixels = crop_w * crop_h

    if pixels > max_pixels:
        # max_pixels is the model's hard input limit, so round DOWN: rounding to nearest
        # can land just above the cap, and then the model silently resizes the image
        # itself -- which breaks the mapping back to original coordinates.
        scale = (max_pixels / pixels) ** 0.5
        size = (max(1, math.floor(crop_w * scale)), max(1, math.floor(crop_h * scale)))
        while size[0] * size[1] > max_pixels and min(size) > 1:
            size = (max(1, size[0] - 1), max(1, size[1] - 1))
        crop = crop.resize(size, Image.LANCZOS)
    elif min_pixels and pixels < min_pixels:
        scale = min((min_pixels / pixels) ** 0.5, max_upscale)
        if scale > 1.0:
            size = (max(1, math.floor(crop_w * scale)), max(1, math.floor(crop_h * scale)))
            crop = crop.resize(size, Image.LANCZOS)

    # The Region is built from the box actually cropped and the size actually produced,
    # so rounding in either step stays consistent with the mapping.
    rendered_box = (float(int(x1)), float(int(y1)),
                    float(int(x1) + crop_w), float(int(y1) + crop_h))
    return crop, Region(box=rendered_box, size=crop.size)
