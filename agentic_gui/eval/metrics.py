"""Click accuracy and the breakdowns the report needs.

Primary metric: a prediction is correct when its point falls inside the
ground-truth box. A prediction with point=None is incorrect, not skipped --
giving up must cost the same as answering wrongly.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from agentic_gui.types import BBox, Point, Prediction, Sample

# Target area as a fraction of the screenshot. ScreenSpot-Pro lives in "tiny".
SIZE_BUCKETS: tuple[tuple[str, float], ...] = (
    ("tiny", 0.001),
    ("small", 0.005),
    ("medium", 0.02),
    ("large", 1.01),
)


def point_in_bbox(point: Point | None, bbox: BBox) -> bool:
    """Edges count as inside: a pixel on the border of a button still clicks it."""
    if point is None:
        return False
    x, y = point
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def size_bucket(sample: Sample) -> str:
    ratio = sample.target_area_ratio
    for name, upper in SIZE_BUCKETS:
        if ratio < upper:
            return name
    return SIZE_BUCKETS[-1][0]


def align(samples: Iterable[Sample], predictions: Iterable[Prediction]) -> list[tuple[Sample, Prediction]]:
    """Pair samples with predictions by id. Missing or extra ids are a bug, not a warning."""
    by_id: dict[str, Prediction] = {}
    for pred in predictions:
        if pred.sample_id in by_id:
            raise ValueError(f"duplicate prediction for {pred.sample_id}")
        by_id[pred.sample_id] = pred

    pairs: list[tuple[Sample, Prediction]] = []
    for sample in samples:
        pred = by_id.pop(sample.sample_id, None)
        if pred is None:
            raise ValueError(f"no prediction for sample {sample.sample_id}")
        pairs.append((sample, pred))
    if by_id:
        raise ValueError(f"predictions for unknown samples: {sorted(by_id)[:5]}")
    return pairs


def _accuracy(pairs: Sequence[tuple[Sample, Prediction]]) -> dict[str, Any]:
    n = len(pairs)
    hits = sum(point_in_bbox(p.point, s.gt_bbox) for s, p in pairs)
    return {"n": n, "hits": hits, "accuracy": hits / n if n else 0.0}


def _group(pairs: Sequence[tuple[Sample, Prediction]], key) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[tuple[Sample, Prediction]]] = {}
    for pair in pairs:
        groups.setdefault(key(pair[0]), []).append(pair)
    return {name: _accuracy(group) for name, group in sorted(groups.items())}


def summarize(samples: Iterable[Sample], predictions: Iterable[Prediction]) -> dict[str, Any]:
    """Everything the report tables are built from, in one dict."""
    pairs = align(samples, predictions)
    n = len(pairs)
    preds = [p for _, p in pairs]

    summary: dict[str, Any] = {"overall": _accuracy(pairs)}
    summary["by_platform"] = _group(pairs, lambda s: s.platform)
    summary["by_element_type"] = _group(pairs, lambda s: s.element_type)
    summary["by_size"] = _group(pairs, size_bucket)
    summary["by_source"] = _group(pairs, lambda s: s.source)
    summary["gave_up"] = sum(p.point is None for p in preds)
    summary["stop_reasons"] = {
        reason: sum(p.stop_reason == reason for p in preds)
        for reason in sorted({p.stop_reason for p in preds})
    }
    summary["cost"] = {
        "calls_total": sum(p.calls for p in preds),
        "tokens_total": sum(p.tokens for p in preds),
        "usd_total": round(sum(p.cost_usd for p in preds), 4),
        "calls_per_sample": round(sum(p.calls for p in preds) / n, 3) if n else 0.0,
        "usd_per_sample": round(sum(p.cost_usd for p in preds) / n, 6) if n else 0.0,
    }
    summary["steps"] = {
        "mean": round(sum(p.steps for p in preds) / n, 3) if n else 0.0,
        "histogram": {
            str(k): sum(p.steps == k for p in preds)
            for k in sorted({p.steps for p in preds})
        },
    }
    return summary


def format_report(summary: dict[str, Any], title: str = "") -> str:
    """Console view of summarize(). The report tables are generated from the dict."""
    lines: list[str] = []
    if title:
        lines.append(title)
    o = summary["overall"]
    lines.append(f"click accuracy  {o['accuracy']:.1%}  ({o['hits']}/{o['n']})")
    for section in ("by_platform", "by_element_type", "by_size", "by_source"):
        rows = summary.get(section, {})
        if len(rows) <= 1 and "unknown" in rows:
            continue
        lines.append(f"  {section.replace('_', ' ')}:")
        for name, stats in rows.items():
            lines.append(f"    {name:<10} {stats['accuracy']:>6.1%}  (n={stats['n']})")
    cost = summary["cost"]
    lines.append(
        f"  cost: {cost['calls_per_sample']} calls/sample, "
        f"${cost['usd_per_sample']:.4f}/sample, ${cost['usd_total']:.2f} total"
    )
    lines.append(f"  steps: mean {summary['steps']['mean']}, gave up {summary['gave_up']}")
    return "\n".join(lines)
