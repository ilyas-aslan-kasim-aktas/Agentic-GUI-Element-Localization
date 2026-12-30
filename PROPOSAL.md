# Project Proposal — Agentic GUI Element Localization

**Course:** AID 401 · Agentic Systems for Computer Vision
**Team:** İlyas Aslan, Kasım Aktaş
**Status:** Draft (Week 1 deliverable)

## 1. Problem

Given a screenshot and a natural-language instruction (e.g. *"click the mute button"*), predict the on-screen
coordinate of the target interface element. This is the GUI grounding step that every screen-control agent
depends on: a wrong coordinate makes the rest of the agent pipeline irrelevant.

State-of-the-art VLMs answer this in a single forward pass and are reasonably strong on phone-sized, low-density
screens, but degrade sharply on high-resolution professional applications, where the target may occupy well under
1% of the image. Our hypothesis is that **an iterative search–verify loop recovers a large part of that gap
without any fine-tuning**, by letting the model look again at native resolution instead of guessing once from a
downscaled image.

## 2. Data

| Dataset | Role | Planned size |
| --- | --- | --- |
| ScreenSpot-v2 | Main benchmark (mobile / desktop / web, text vs. icon split) | Full test set |
| ScreenSpot-Pro | Difficulty stress test (high-res professional apps) | ~200-sample subset (cost) |
| OSWorld-G | Optional generalization check | Only if time permits |

All three ship ground-truth bounding boxes, so the metric is computable offline with no human labelling.

## 3. Baseline (Week 2)

The same VLM, one prompt, one answer: screenshot (resized to the model's input limit) + instruction → `(x, y)`.
No cropping, no retries. This is the single-pass reference every later number is compared against, and it also
fixes our prompt format, coordinate convention and evaluation harness.

## 4. Agent design

**Perceive.** The full screenshot is read at reduced resolution; in parallel an OCR pass produces text boxes,
which are matched against the instruction when it names visible text.

**Reason and plan.** The model either commits to a coordinate or names a region of interest to inspect — chosen
from OCR candidates when available, otherwise from a coarse grid over the screenshot.

**Act (tools).**
- `crop_zoom(region)` — re-reads that region at native resolution and returns local coordinates
- `ocr(image)` — text elements and their boxes
- `map_to_global(local_xy, region)` — coordinate bookkeeping
- *(stretch)* a UI element region proposer for icon-only targets

**Check and revise.** A verifier call crops a small patch around the predicted point and asks whether it contains
the described element. On rejection the region is excluded and the loop proposes the next candidate.

**Stopping rule.** Stop when the verifier accepts, or after **4 iterations**, returning the highest-confidence
candidate seen. This gives at least two reasoning/action steps on every non-trivial sample and bounds cost.

## 5. Evaluation

- **Primary:** click accuracy — predicted point falls inside the ground-truth box
- **Breakdowns:** platform (mobile / desktop / web), element type (text / icon), target size
- **Cost:** VLM calls, tokens and USD per sample; steps-to-stop distribution
- **Ablations:** single-pass baseline · loop without zoom · loop without verifier · loop without OCR · max steps ∈ {1, 2, 4}
- **Error analysis:** manual review of ~50 failures, categorized (wrong region chosen, correct region but wrong
  point, verifier false accept, verifier false reject, instruction ambiguity)

## 6. Timeline

| Week | Work |
| --- | --- |
| 1 | Proposal, dataset download, evaluation harness and metric |
| 2 | Single-pass baseline running end to end on ScreenSpot-v2 |
| 3–4 | Agent loop: crop/zoom, OCR, verifier, planner, stopping rule |
| 5 | Full evaluation, ablations, error analysis, ScreenSpot-Pro subset |
| 6 | Report (6–8 pages), demo, presentation |

## 7. Risks and budget

- **API cost.** Up to 4 calls per sample on high-resolution images is the main expense. Mitigations: cached
  responses keyed by (image, instruction, step), the Pro subset instead of the full set, and a hard per-run call
  cap. Budget is tracked per experiment.
- **Scope.** ScreenSpot-v2 is the committed benchmark; Pro is a subset; OSWorld-G is explicitly optional.
- **Reproducibility.** Fixed seeds, pinned model versions, every run writes a config + per-sample prediction log.
- **Licence and privacy.** All datasets are public benchmarks of application screenshots; no personal data.
