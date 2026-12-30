"""Tests for the scoring core. Runs with pytest, or standalone: python3 tests/test_metrics.py

Everything here is synthetic -- no images, no model, no network -- so the harness
can be trusted before a single API call is paid for.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentic_gui.eval.metrics import (  # noqa: E402
    align,
    format_report,
    point_in_bbox,
    size_bucket,
    summarize,
)
from agentic_gui.types import Prediction, Sample  # noqa: E402


def make_sample(sid: str, bbox=(10, 10, 30, 20), size=(100, 100), **kw) -> Sample:
    return Sample(
        sample_id=sid,
        image_path=f"{sid}.png",
        instruction="click the mute button",
        gt_bbox=bbox,
        image_size=size,
        **kw,
    )


def make_pred(sid: str, point, **kw) -> Prediction:
    return Prediction(sample_id=sid, point=point, **kw)


def test_point_inside_and_outside() -> None:
    box = (10.0, 10.0, 30.0, 20.0)
    assert point_in_bbox((20, 15), box)
    assert not point_in_bbox((5, 15), box)
    assert not point_in_bbox((20, 25), box)


def test_box_edges_count_as_inside() -> None:
    box = (10.0, 10.0, 30.0, 20.0)
    for corner in [(10, 10), (30, 20), (10, 20), (30, 10)]:
        assert point_in_bbox(corner, box), corner


def test_giving_up_is_incorrect() -> None:
    assert not point_in_bbox(None, (0.0, 0.0, 100.0, 100.0))


def test_size_buckets_track_target_area() -> None:
    # 20x10 in 100x100 = 2% -> large; 2x2 = 0.04% -> tiny
    assert size_bucket(make_sample("a", (10, 10, 30, 20), (100, 100))) == "large"
    assert size_bucket(make_sample("b", (10, 10, 12, 12), (100, 100))) == "tiny"
    assert size_bucket(make_sample("c", (0, 0, 10, 10), (100, 100))) == "medium"


def test_align_rejects_mismatched_ids() -> None:
    samples = [make_sample("a"), make_sample("b")]
    for bad, why in [
        ([make_pred("a", (1, 1))], "missing prediction"),
        ([make_pred("a", (1, 1)), make_pred("a", (1, 1))], "duplicate prediction"),
        ([make_pred("a", (1, 1)), make_pred("b", (1, 1)), make_pred("c", (1, 1))], "unknown sample"),
    ]:
        try:
            align(samples, bad)
        except ValueError:
            continue
        raise AssertionError(f"align() accepted {why}")


def test_summarize_counts_hits_and_breakdowns() -> None:
    samples = [
        make_sample("a", platform="web", element_type="text"),
        make_sample("b", platform="web", element_type="icon"),
        make_sample("c", platform="mobile", element_type="icon"),
        make_sample("d", platform="mobile", element_type="icon"),
    ]
    preds = [
        make_pred("a", (20, 15)),   # hit
        make_pred("b", (99, 99)),   # miss
        make_pred("c", (11, 11)),   # hit
        make_pred("d", None),       # gave up -> miss
    ]
    s = summarize(samples, preds)

    assert s["overall"] == {"n": 4, "hits": 2, "accuracy": 0.5}
    assert s["by_platform"]["web"]["accuracy"] == 0.5
    assert s["by_platform"]["mobile"]["accuracy"] == 0.5
    assert s["by_element_type"]["text"]["accuracy"] == 1.0
    assert s["by_element_type"]["icon"]["n"] == 3
    assert s["gave_up"] == 1


def test_summarize_aggregates_cost_and_steps() -> None:
    samples = [make_sample("a"), make_sample("b")]
    preds = [
        make_pred("a", (20, 15), steps=1, calls=1, tokens=1000, cost_usd=0.01, stop_reason="single_pass"),
        make_pred("b", (20, 15), steps=3, calls=4, tokens=5000, cost_usd=0.05, stop_reason="verified"),
    ]
    s = summarize(samples, preds)

    assert s["cost"]["calls_total"] == 5
    assert s["cost"]["usd_total"] == 0.06
    assert s["cost"]["calls_per_sample"] == 2.5
    assert s["steps"]["mean"] == 2.0
    assert s["steps"]["histogram"] == {"1": 1, "3": 1}
    assert s["stop_reasons"] == {"single_pass": 1, "verified": 1}


def test_empty_run_does_not_divide_by_zero() -> None:
    s = summarize([], [])
    assert s["overall"]["accuracy"] == 0.0
    assert s["cost"]["usd_per_sample"] == 0.0


def test_format_report_is_printable() -> None:
    samples = [make_sample("a", platform="web")]
    text = format_report(summarize(samples, [make_pred("a", (20, 15), calls=1)]), title="demo")
    assert "click accuracy" in text and "100.0%" in text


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
