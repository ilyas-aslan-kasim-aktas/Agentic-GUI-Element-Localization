"""Tests for crop/zoom and coordinate mapping.

A coordinate bug does not crash: it returns a plausible-looking point that is simply
wrong, and it shows up weeks later as "the agent is bad at small targets". So these
tests are deliberately paranoid, and the last one checks the whole chain against a
marker whose true position is known by construction.

Runs with pytest, or standalone: python3 tests/test_crop.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image  # noqa: E402

from agentic_gui.tools.crop import (  # noqa: E402
    Region,
    clamp_box,
    grid_regions,
    pad_box,
    region_around,
    render_region,
    to_global,
    to_local,
)

CLOSE = 1e-6


def approx(a: float, b: float, tol: float = CLOSE) -> bool:
    return abs(a - b) <= tol


# --------------------------------------------------------------------------- Region


def test_scale_reflects_rendered_size() -> None:
    region = Region(box=(100.0, 200.0, 300.0, 300.0), size=(400, 100))
    assert approx(region.scale_x, 2.0)  # 200 px wide shown as 400
    assert approx(region.scale_y, 1.0)  # 100 px tall shown as 100
    assert approx(region.zoom, 1.5)


def test_degenerate_regions_are_rejected() -> None:
    for box, size in [((10.0, 10.0, 10.0, 20.0), (5, 5)), ((0.0, 0.0, 5.0, 5.0), (0, 5))]:
        try:
            Region(box=box, size=size)
        except ValueError:
            continue
        raise AssertionError(f"Region accepted {box} {size}")


# ------------------------------------------------------------------------- mapping


def test_crop_corners_map_to_box_corners() -> None:
    region = Region(box=(100.0, 50.0, 300.0, 150.0), size=(400, 200))
    assert to_global((0.0, 0.0), region) == (100.0, 50.0)
    gx, gy = to_global((400.0, 200.0), region)
    assert approx(gx, 300.0) and approx(gy, 150.0)


def test_round_trip_survives_zoom_and_shrink() -> None:
    rng = random.Random(0)
    for _ in range(300):
        x1, y1 = rng.uniform(0, 500), rng.uniform(0, 500)
        box = (x1, y1, x1 + rng.uniform(5, 400), y1 + rng.uniform(5, 400))
        region = Region(box=box, size=(rng.randint(8, 900), rng.randint(8, 900)))
        point = (rng.uniform(box[0], box[2]), rng.uniform(box[1], box[3]))

        back = to_global(to_local(point, region), region)
        assert approx(back[0], point[0], 1e-9) and approx(back[1], point[1], 1e-9)


def test_zoom_does_not_move_the_centre() -> None:
    """Magnifying a region must not shift where things are."""
    box = (200.0, 100.0, 300.0, 200.0)
    centre = (250.0, 150.0)
    for size in [(100, 100), (400, 400), (37, 91)]:
        region = Region(box=box, size=size)
        back = to_global(to_local(centre, region), region)
        assert approx(back[0], 250.0, 1e-9) and approx(back[1], 150.0, 1e-9)


# -------------------------------------------------------------------------- boxes


def test_clamp_pulls_boxes_inside() -> None:
    assert clamp_box((-10.0, -5.0, 2000.0, 900.0), (1000, 800)) == (0.0, 0.0, 1000.0, 800.0)
    assert clamp_box((10.0, 10.0, 20.0, 20.0), (1000, 800)) == (10.0, 10.0, 20.0, 20.0)


def test_region_around_stays_inside_at_the_corner() -> None:
    box = region_around((5.0, 5.0), radius=50.0, image_size=(1000, 800))
    assert box == (0.0, 0.0, 55.0, 55.0)
    box = region_around((995.0, 795.0), radius=50.0, image_size=(1000, 800))
    assert box == (945.0, 745.0, 1000.0, 800.0)


def test_pad_box_grows_by_its_own_size() -> None:
    assert pad_box((100.0, 100.0, 200.0, 150.0), 0.5, (1000, 800)) == (50.0, 75.0, 250.0, 175.0)


# --------------------------------------------------------------------------- grid


def test_grid_covers_every_pixel() -> None:
    size = (1000, 800)
    boxes = grid_regions(size, rows=3, cols=3, overlap=0.2)
    assert len(boxes) == 9
    assert approx(min(b[0] for b in boxes), 0.0)
    assert approx(min(b[1] for b in boxes), 0.0)
    assert approx(max(b[2] for b in boxes), 1000.0)
    assert approx(max(b[3] for b in boxes), 800.0)

    rng = random.Random(1)
    for _ in range(2000):
        px, py = rng.uniform(0, 1000), rng.uniform(0, 800)
        assert any(b[0] <= px <= b[2] and b[1] <= py <= b[3] for b in boxes)


def test_overlap_keeps_small_elements_whole_in_some_cell() -> None:
    """The reason overlap exists: an element on a cell boundary must survive intact."""
    size = (1000, 800)
    overlap, rows, cols = 0.25, 2, 3
    boxes = grid_regions(size, rows=rows, cols=cols, overlap=overlap)
    cell_w = boxes[0][2] - boxes[0][0]
    cell_h = boxes[0][3] - boxes[0][1]
    max_w, max_h = cell_w * overlap, cell_h * overlap

    rng = random.Random(2)
    for _ in range(2000):
        w, h = rng.uniform(1, max_w), rng.uniform(1, max_h)
        x1, y1 = rng.uniform(0, 1000 - w), rng.uniform(0, 800 - h)
        element = (x1, y1, x1 + w, y1 + h)
        whole = any(
            b[0] <= element[0] and b[1] <= element[1] and element[2] <= b[2] and element[3] <= b[3]
            for b in boxes
        )
        assert whole, f"element {element} was split across every cell"


def test_single_cell_grid_is_the_whole_image() -> None:
    assert grid_regions((640, 480), rows=1, cols=1) == [(0.0, 0.0, 640.0, 480.0)]


# ------------------------------------------------------------------------ render


def test_render_shrinks_to_the_pixel_budget() -> None:
    image = Image.new("RGB", (4000, 3000), "white")
    crop, region = render_region(image, (0.0, 0.0, 4000.0, 3000.0), max_pixels=1_000_000)
    assert crop.size[0] * crop.size[1] <= 1_000_000
    assert region.zoom < 1.0


def test_pixel_budget_is_never_exceeded() -> None:
    """Regression guard. Rounding to nearest used to land a few hundred pixels over the
    cap, which makes the model resize the image itself and silently breaks the mapping."""
    rng = random.Random(3)
    for _ in range(60):
        width, height = rng.randint(300, 4200), rng.randint(300, 3200)
        budget = rng.choice([250_000, 1_000_000, 1_280_000])
        image = Image.new("RGB", (width, height), "white")
        crop, region = render_region(image, (0.0, 0.0, float(width), float(height)),
                                     max_pixels=budget)
        assert crop.size[0] * crop.size[1] <= budget, (
            f"{width}x{height} -> {crop.size} exceeds {budget}"
        )
        # and the mapping must still be exact after the resize
        back = to_global(to_local((width / 3, height / 3), region), region)
        assert approx(back[0], width / 3, 1e-6) and approx(back[1], height / 3, 1e-6)


def test_render_magnifies_a_tiny_region_but_not_past_the_cap() -> None:
    image = Image.new("RGB", (1000, 800), "white")
    crop, region = render_region(
        image, (100.0, 100.0, 120.0, 120.0), min_pixels=400_000, max_upscale=4.0
    )
    assert region.zoom <= 4.0 + CLOSE
    assert crop.size == (80, 80)  # 20 px * 4


def test_render_leaves_a_well_sized_region_alone() -> None:
    image = Image.new("RGB", (1000, 800), "white")
    crop, region = render_region(image, (100.0, 100.0, 400.0, 300.0), max_pixels=1_000_000)
    assert crop.size == (300, 200)
    assert approx(region.zoom, 1.0)


def test_render_refuses_a_sliver() -> None:
    image = Image.new("RGB", (1000, 800), "white")
    try:
        render_region(image, (10.0, 10.0, 10.4, 60.0))
    except ValueError:
        return
    raise AssertionError("render_region accepted a sub-pixel region")


# ------------------------------------------------- the one that would catch a real bug


def test_marker_survives_the_full_crop_zoom_mapback_chain() -> None:
    """Put a mark at a known pixel, zoom into it, find it, map back. Must land on itself.

    This is the end-to-end check: any sign error, off-by-one or scale mix-up in the
    chain moves the recovered point away from the truth.
    """
    width, height = 1600, 1200
    truth = (1103.0, 457.0)
    image = Image.new("RGB", (width, height), "white")
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            image.putpixel((int(truth[0]) + dx, int(truth[1]) + dy), (255, 0, 0))

    # The agent's move: look at a window around a guess that is deliberately off-centre.
    window = region_around((truth[0] - 30, truth[1] + 25), radius=90, image_size=(width, height))
    crop, region = render_region(image, window, min_pixels=250_000, max_upscale=4.0)
    assert region.zoom > 1.0, "the point of this test is that zooming happened"

    reds = [
        (x, y)
        for x in range(crop.size[0])
        for y in range(crop.size[1])
        if crop.getpixel((x, y))[0] > 200 and crop.getpixel((x, y))[1] < 100
    ]
    assert reds, "marker vanished in the crop"
    local = (sum(p[0] for p in reds) / len(reds), sum(p[1] for p in reds) / len(reds))

    recovered = to_global(local, region)
    assert abs(recovered[0] - truth[0]) <= 1.5, f"x off by {recovered[0] - truth[0]:.2f}"
    assert abs(recovered[1] - truth[1]) <= 1.5, f"y off by {recovered[1] - truth[1]:.2f}"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {exc.__class__.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
