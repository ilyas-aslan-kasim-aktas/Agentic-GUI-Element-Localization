# Which machine runs our experiments?

Decision needed before Week 2 (baseline must be running). Written for both team members.

## Why this is not just an IT question

Our claim is: *an iterative search-and-verify loop beats a single-pass VLM, especially on small
targets in high-resolution screens.* The baseline and the agent must therefore see the **same
images at the same resolution**. If we are forced to shrink screenshots so the model fits in
memory, we damage the baseline exactly where our hypothesis lives — and a reviewer can fairly say
our improvement is just undoing our own downscaling.

So the hardware decides how strong a claim we are allowed to make.

## The numbers we verified

| | |
| --- | --- |
| Dataset | ScreenSpot-v2, 1272 samples, 730 screenshots, up to 2880×2774 |
| Visual tokens | Qwen2.5-VL uses roughly `pixels / 784` tokens → a 2560×1440 shot ≈ **4,700 tokens** |
| Qwen2.5-VL-7B | 16.6 GB in bf16, ≈4.1 GB at 4-bit |
| Qwen2.5-VL-3B | 7.5 GB in bf16, ≈1.9 GB at 4-bit |
| Kasım's PC | RTX 4050 Laptop, **6.1 GB VRAM**, 31 GB RAM |
| İlyas's Mac | Apple M5, **32 GB unified memory** (one pool shared by CPU and GPU; macOS caps what the GPU may wire to roughly 21-24 GB of it by default, raisable) |
| Colab L4 (AI Pro) | **24 GB VRAM**, ~200 compute units/month ≈ ~100 h on L4, ~$20/month |

Weight size is not the whole story: the ~4,700 visual tokens per screenshot need room on top of
the weights, and that is what rules the 7B out on a 6 GB card.

---

## Option A — Kasım's PC is the official machine (free)

**Model:** Qwen2.5-VL-**3B** at 4-bit (~1.9 GB), leaving ~4 GB for visual tokens.

| Good | Bad |
| --- | --- |
| Costs nothing, always available | 7B does not fit; 4-bit 7B leaves ~2 GB for 4,700 visual tokens → OOM or forced downscaling |
| Instant iteration, no quota, no session limits | 3B is the weaker grounding model, so the headline numbers are lower |
| Kasım can rerun any experiment at any hour | Laptop GPU over multi-hour runs: thermal throttling, machine unusable meanwhile |
| | Python 3.14 is new — `bitsandbytes` / `autoawq` wheels unverified, this could cost days |

**What the report must then say:** that we evaluated a 3B model and capped input resolution. Honest,
but it weakens the central claim.

## Option B — İlyas's Mac is the official machine (free)

**Model:** Qwen2.5-VL-**7B** via MLX, **full resolution, no cap**. With 32 GB unified we are not
forced down to 4-bit: the 8-bit build (8.9 GB) runs comfortably and sits very close to bf16 quality,
and bf16 itself (16.6 GB) fits if we raise the GPU wired limit.

| Good | Bad |
| --- | --- |
| 7B at native resolution — the claim stays clean | Every official rerun depends on İlyas being free; there will be many reruns |
| Costs nothing, no quota, no session limits, dataset stays local | MLX is a different backend than our dev machine: same model can give slightly different numbers |
| M5's GPU handles long visual prompts well | One person's laptop is tied up for hours at a time, repeatedly, for six weeks |

**The question for İlyas:** are you willing to be the evaluation machine for six weeks, including
reruns at short notice when a prompt or stopping rule changes?

## Option C — Colab (Google AI Pro, ~$20/month)

**Model:** Qwen2.5-VL-**7B**, L4 with 24 GB, **full resolution**, bf16 or 4-bit.

| Good | Bad |
| --- | --- |
| Can run bf16 without touching memory limits | Costs money — and at 32 GB the Mac reaches practically the same quality, so this buys convenience, not capability |
| **Both of us can run the official config** — no single person is the bottleneck | GPU is not guaranteed: Pro users report getting T4 (16 GB) instead of L4 |
| Notebook-native, matches how we already work | Sessions are ephemeral: 2 GB dataset must live on Drive, long runs can disconnect |
| ~100 L4 hours/month, far cheaper than paying per API call | Compute units deplete; careless reruns burn the month |

**Required engineering either way:** predictions written incrementally so a run can resume, and the
GPU type logged per run — a run that silently landed on a T4 is not comparable to the others.

---

## Recommendation

**C for official runs, A for development.** Kasım's PC runs 3B locally for prompt debugging and
20-sample smoke tests — free, instant, no quota. Colab runs every number that goes in the report,
in one fixed configuration both of us can reproduce. İlyas's Mac stays as a one-off cross-check:
if the same model on a different backend gives the same accuracy, that is a reproducibility result
worth a line in the report.

**If we do not want to spend money: Option B, not A.** A free 7B at full resolution on the Mac is
scientifically better than a free 3B at reduced resolution on the PC. With 32 GB of unified memory
the Mac can run the 8-bit build, which is close enough to bf16 that paying for Colab no longer buys
us a better model — it buys the ability for both of us to launch official runs independently. The
real cost of Option B is İlyas's time and machine availability, and that is his call, not ours.

**What we must not do:** run the baseline on one machine and the agent on another. The comparison
is the entire project; it has to come from one configuration.

## Decision

- [ ] Option A — PC, 3B
- [ ] Option B — Mac, 7B
- [ ] Option C — Colab, 7B  *(recommended, with A as the dev loop)*

Decide by: start of Week 2.
