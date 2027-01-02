# 2-minute submission video — narration and shot plan

Submission requires a 2-minute video that (1) briefly introduces the problem, data and system,
(2) shows the agent working on a real example, and (3) briefly discusses the results.

Narration is in English, to match the report. Timings assume ~145 words per minute.
Total: 276 words, about 1:54 spoken, leaving a few seconds of margin under the limit.

Segments A and C need no model: every visual is a stored output in `notebooks/03_demo.ipynb`.
Segment B is a genuinely live run on a screenshot the model has never seen, recorded on the Apple
machine. Cell 24 of the same notebook is the safe fallback if the live run fails on the day.

---

## Segment A — Problem, data, system · 0:00–0:24 · 58 words

> GUI agents have to click the right thing. On professional software — Android Studio, Illustrator,
> CAD — the targets are tiny. The one in this screenshot is fifty-two by twenty-four pixels: about
> one six-thousandth of a 4K screen. A single-pass vision model guesses, and misses. We asked
> whether the same model does better if it is allowed to look again.

**On screen**

| Time | Show | Source |
|---|---|---|
| 0:00–0:10 | Title card: project title, both names, course code | make one slide, or the notebook's top heading |
| 0:10–0:24 | Full 3840x2160 Android Studio screenshot, red GT box visible | `notebooks/03_demo.ipynb` cell 9 output, left panel |

Say "one six-thousandth" while the cursor circles the target. The number is exact: the target is
0.0150% of the screen, 1/6,646.

---

## Segment B — The loop, live on an unseen screenshot · 0:24–1:20 · 129 words

Recorded on the Apple machine, where the weights fit. The screenshot is captured shortly before
the take, so the cache cannot hold it and the model generates for real. Every line of the trace
says `MODEL GENERATED`, on camera.

> Our agent is Qwen3-VL-4B, unchanged, wrapped in a three-step loop. It looks once and gets a first
> guess. It crops a window around that guess, enlarges it, and asks again — the zoom step. Then it
> proposes an alternative and compares the two side by side, in both orders, keeping the challenger
> only if it wins both times. It stops when the comparison settles, or after four rounds.
>
> This screenshot was taken a minute ago. The model has never seen it. Call one: it looks at the
> whole screen and points here. Call two: it crops thirty-five percent around that point and asks
> the same question of the enlarged window. Watch the answer move onto the target. Nothing here is
> replayed — the model is generating as you watch.

**On screen**

| Time | Show | Source |
|---|---|---|
| 0:24–0:40 | The loop as a diagram or bullet list while describing it | one slide: look -> zoom -> challenge -> compare -> stop |
| 0:40–0:48 | The fresh screenshot and the instruction being typed | `LIVE_IMAGE` / `LIVE_INSTRUCTION` in cell 26 |
| 0:48–1:10 | The trace appearing call by call: view, `MODEL GENERATED`, reply, ring | cell 26 output of `notebooks/03_demo.ipynb` |
| 1:10–1:20 | The final window: red ring on the target | same cell, last image |

Set `pause=1.0` so each call stays on screen long enough to read. A five-call run takes about
20 seconds of generation on the M5, which fits this segment.

### Recording the live run — read before the take

- **Do the model load before you hit record.** Run the cell once on a throwaway screenshot so the
  8 GB of weights are in memory. Loading on camera costs a minute of dead air.
- **The first take is the only live one.** Every reply is written to `results/vlm_cache.jsonl` as
  it is produced, so a second run of the *same* screenshot and instruction reads from disk and the
  trace will say `from cache`. For a retake, use a different screenshot or a different instruction.
- **Rehearse on a different screenshot than the one you film.** Checking that an instruction works
  is exactly what burns its live status.
- **There is no ground truth for a fresh screenshot**, so leave `LIVE_BBOX = None`. The video shows
  the click the agent chose, which is what a real GUI agent would act on. Do not claim a hit.
- Pick an instruction with a small, unambiguous target — a toolbar icon, a specific row — so the
  zoom step visibly changes the answer. A large button is found on the first call and the loop has
  nothing to show.
- After the take, `results/vlm_cache.jsonl` has new lines. That is expected; commit them.

If the live run misbehaves on the day, cell 24 replays a checked example with the identical trace
format and an assertion against the stored run. Same visuals, no risk.

---

## Segment C — Results · 1:20–1:58 · 87 words

> Across a hundred and fifty-six ScreenSpot-Pro examples, accuracy rises from forty-four point nine
> to sixty-one point five percent. Sixteen points, with no training.
>
> But that gain is not self-checking. Zoom rescued thirty-one cases. The comparison step corrected
> exactly one, at five model calls instead of one. And where the agent still failed, the target was
> never even a candidate in fifty-two of sixty errors.
>
> On everyday screens the same loop scores ninety-two against a baseline of ninety-six: zooming
> throws away context. Look closer — but know when.

**On screen**

| Time | Show | Source |
|---|---|---|
| 1:20–1:32 | Accuracy comparison, baseline vs agent | `results/accuracy.pdf` |
| 1:32–1:44 | The 31 / 50 / 1 / 52 group counts | cell 5 output |
| 1:44–1:52 | The ScreenSpot-v2 context-loss panel | cell 17 output |
| 1:52–1:58 | Closing summary table, three methods side by side | cell 19 output |

---

## Numbers used, all recomputed from `results/`

| Claim in the narration | Value | Where it comes from |
|---|---|---|
| target 52 x 24 px, ~1/6,646 of the screen | 0.0150% | `android_studio_macos_13` bbox vs 3840x2160 |
| baseline accuracy | 70/156 = 44.9% | `results/test_results.jsonl` |
| agent accuracy | 96/156 = 61.5% | same |
| gain | +16.7 points, McNemar p < 0.0001 | 31 gained vs 5 lost |
| zoom rescued | 31 cases | agent hit, baseline miss |
| comparison corrected | 1 case | `illustrator_windows_5` |
| cost of the comparison | 4.97 calls / 21.2 s vs 1.00 / 5.6 s | mean over 156 |
| target never a candidate | 52 of 60 errors | demo cell 5 |
| ScreenSpot-v2 | agent 92.0% vs baseline 96.0% | `results/screenspot_v2_results.jsonl` |

Do not say the v2 drop is significant. It is 2 gained against 8 lost, p = 0.11. "The loop did not
help here" is supported; "the loop hurts" is not.

---

## Running it on the recording machine

1. `git pull`, then `python -m pip install -r requirements.txt`. Install the torch wheel that fits
   the machine; `requirements.txt` deliberately does not pin a build.
2. Open `notebooks/03_demo.ipynb` and Run All. It takes under a minute and needs no model. It
   fetches what is missing by itself:
   - ScreenSpot-Pro annotations, 0.8 MB, if this checkout never had them;
   - the four ScreenSpot-Pro screenshots, 17.8 MB.
3. **The one thing it cannot fetch** is the ScreenSpot-v2 screenshot for the last panel, because the
   v2 images ship inside a 1.33 GB zip. It looks in two places and accepts either:
   - `data/screenspot_v2/images/` — what `scripts/download_screenspot_v2.py` creates;
   - `data/screenspot_v2_sample/` — what the v2 section of `agentic_gui_localization.ipynb`
     creates, pulling single images out of the remote zip.
   On the machine that ran the experiments the second one already exists. If neither does, cell 3
   stops with both paths printed.
4. Cells 1 to 24 never load the weights. Cell 24 runs the real agent loop on a recorded example and
   asserts that it reproduces the stored run, so it also serves as a check that the checkout is
   intact.
5. For segment B, set `LIVE_IMAGE`, `LIVE_INSTRUCTION` and leave `LIVE_BBOX = None` in the last
   cell. That is the only cell that loads `Qwen/Qwen3-VL-4B-Instruct`: about 8 GB of weights,
   already in the Hugging Face cache on the machine that ran the experiments. It needs roughly
   16 GB of memory; 6 GB of VRAM is not enough.

---

## Recording notes

- **Segments A and C: do not re-run anything on camera.** Open the executed
  `notebooks/03_demo.ipynb` and scroll. Those outputs are stored, so there is no model, no GPU and
  no failure mode in those takes. Only segment B runs the model, and only on the Apple machine.
- Record at 1920x1080. Set the notebook zoom to about 150% and collapse the file sidebar, otherwise
  the figure text is unreadable at video bitrates.
- Collapse the code input of cells 1, 3, 5 and 7 before recording. Their output matters, their
  source does not, and they waste screen height.
- Record the three segments separately and cut them together. A single 2-minute take is not worth
  the retries.
- Check the final duration before export. The limit is 2 minutes; this script lands at about 1:54 of speech.
