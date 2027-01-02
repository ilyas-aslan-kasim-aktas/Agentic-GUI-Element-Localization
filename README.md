# Agentic GUI Element Localization

AID 401 – Agentic Systems for Computer Vision · İlyas Aslan, Kasım Aktaş

Given a screenshot and an instruction such as *"save a file"*, find the point to click. We ask whether an agent
that zooms in and checks its own candidates beats a single look by the **same** vision-language model
(Qwen3-VL-4B, run locally).

**Start here:**

- [agentic_gui_localization.ipynb](agentic_gui_localization.ipynb) – baseline, agent, evaluation, ablations and cost estimate
- [report/report.pdf](report/report.pdf) – final report

## Results

Accuracy: the share of examples whose predicted point lies inside the target box.

| Method | ScreenSpot-Pro (156 examples) | ScreenSpot-v2 (150 examples) |
| --- | --- | --- |
| Baseline (single pass) | 44.9% | **96.0%** |
| Agent without comparison (look + zoom) | 60.9% | 92.0% |
| Agent (full) | **61.5%** | 92.0% |

- **Professional software, tiny targets:** the agent gains 16.7 points (p < 0.001). Almost all of the gain comes from zooming.
- **Everyday screens, larger targets:** the agent does not help (−4.0 points, p = 0.11). Zooming adds detail but can cut
  off context, such as the label next to a switch.
- **Self-checking adds little:** the comparison step solves only one more example on ScreenSpot-Pro and none on ScreenSpot-v2.

## How the agent works

1. **Look** – guess a point on the full screenshot (identical to the baseline).
2. **Zoom** – enlarge the area around the guess and locate the target again. The result is the *champion*.
3. **Challenge** – cover the places already considered and search again, first nearby, then on the full screen.
4. **Compare** – show both candidates to the model. The challenger must win in both orders (A/B and B/A).

The agent stops when the champion survives a comparison, or after both searches.

## Run the notebook

Open `agentic_gui_localization.ipynb` and choose *Run All*. It runs on Apple Silicon or on a CUDA GPU (e.g. Colab).
We used Python 3.12 on an Apple M5 with 24 GB of memory.

- **Packages:** `torch`, `transformers` (4.57 or newer), `huggingface_hub`, `pandas`, `numpy`, `matplotlib`, `pillow`.
  The notebook installs `transformers` and `huggingface_hub` if they are missing.
- **No API key is needed.** An optional Hugging Face token (`HF_TOKEN`) is read from the environment or from Colab
  Secrets. Never write keys into the notebook.
- **Saved replies:** `results/vlm_cache.jsonl` holds every model reply, so a normal re-run only downloads the
  screenshots (about 0.6 GB) and does not run the model.
- **From scratch:** delete that file. The notebook then downloads the model (about 9 GB) and needs about 3 hours for
  the two test sets, plus the time for the development set.

## Repository

```
agentic_gui_localization.ipynb   main notebook: all experiments in the report
report/                          LaTeX source and PDF of the final report
results/                         model replies, one record per prediction, charts

agentic_gui/                     shared, unit-tested code
  types.py                         Sample / Prediction / Step / Predictor contracts
  tools/crop.py                    crop, zoom, grid search, coordinate mapping
  eval/metrics.py                  click accuracy and breakdowns
notebooks/
  03_demo.ipynb                    DEMO: replays stored runs, no model or GPU needed
  01_data_loader.ipynb             early exploration: full ScreenSpot-v2 -> Sample
  02_tools_crop_zoom.ipynb         early exploration: crop and zoom on real screenshots
scripts/                         download of the full ScreenSpot-v2 release (1.3 GB)
tests/                           pytest for agentic_gui/
data/                            datasets (not in git)
```

The main notebook is self-contained and does not import `agentic_gui/`.

## Demo

`notebooks/03_demo.ipynb` replays runs stored in `results/` and needs **no model, no GPU and no
network** beyond fetching four screenshots the first time. It walks through one example per finding:
zoom rescuing an answer, the comparison keeping the champion, the single case in 156 where the
comparison correctly switched, a failure where the target was never a candidate, and a ScreenSpot-v2
example where zooming loses the context and the answer. Points, outcomes and stop reasons are read
from the run; crops and the A/B sheet are redrawn with the run's own parameters.

Tests and exploration notebooks (`requirements.txt` covers these):

```
python -m pip install -r requirements.txt
python -m pytest tests/ -q
python scripts/download_screenspot_v2.py     # once, then run notebooks/01 top to bottom
```

Build the report with [Tectonic](https://tectonic-typesetting.github.io):

```
cd report && tectonic -X compile report.tex
```

## Planning documents

These were written before the experiments and describe the original plan, not the final system.

- [PROPOSAL.md](PROPOSAL.md) – Week 1 proposal. The final system uses ScreenSpot-Pro as the main benchmark, has no OCR
  step, and compares candidates instead of asking a yes/no verifier.
- [docs/compute-decision.md](docs/compute-decision.md) – comparison of the available machines. In the end we ran
  Qwen3-VL-4B on the Mac.

## Datasets

| Dataset | Used for | License |
| --- | --- | --- |
| [ScreenSpot-Pro](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) | development (26 examples) and main test (156) | MIT |
| [ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) | second test set (150) | Apache 2.0 |
