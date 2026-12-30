# Agentic GUI Element Localization

## Project Overview

This project explores an agentic approach to GUI element localization. Given a screenshot and a natural language instruction, the system aims to identify the location of the target interface element. We investigate whether iterative visual search, tool selection, and verification can improve localization accuracy compared to single-step approaches.

## Proposal

The Week 1 project proposal — problem statement, agent design, baseline, evaluation plan and timeline — is in [PROPOSAL.md](PROPOSAL.md).

## Setup

The project runs in the shared environment at `~/vscode/jupyter/.jupi` (Python 3.14):

```
~/vscode/jupyter/.jupi/bin/python -m pip install -r requirements.txt
~/vscode/jupyter/.jupi/bin/python -m pytest tests/ -q
```

## Working layout

The work happens in notebooks; only the shared contracts and the scoring code stay as modules, so
they can be unit tested and reused by every notebook.

```
notebooks/        work surface, run in order
  01_data_loader.ipynb    raw ScreenSpot-v2 -> Sample, writes samples.jsonl
  02_tools_crop_zoom.ipynb  visual check of crop/zoom on real screenshots
agentic_gui/      importable core
  types.py                Sample / Prediction / Step / Predictor contracts
  tools/crop.py           crop, zoom, grid search, coordinate mapping
  eval/metrics.py         click accuracy + breakdowns
scripts/          one-off fetches
tests/            pytest over the core
data/             datasets + samples.jsonl (not in git)
```

Notebooks hand data to each other through files, never by importing one another:
`01` writes `data/screenspot_v2/samples.jsonl` and later notebooks read it.

```
~/vscode/jupyter/.jupi/bin/python scripts/download_screenspot_v2.py   # ~1.3 GB, once
~/vscode/jupyter/.jupi/bin/jupyter lab                                # then run 01 top to bottom
```

## Decisions

- [Which machine runs our experiments](docs/compute-decision.md) — open, needed before Week 2.

## Datasets

| Dataset | Description | Link |
| --- | --- | --- |
| ScreenSpot-v2 | GUI grounding across mobile, desktop, and web interfaces. | [Hugging Face](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) |
| ScreenSpot-Pro | GUI grounding in complex, high-resolution professional applications. | [Hugging Face](https://huggingface.co/datasets/likaixin/ScreenSpot-Pro) |
| OSWorld-G | GUI grounding on desktop computer interfaces. | [Official repository](https://github.com/xlang-ai/OSWorld-G) |

## Team

- İlyas Aslan
- Kasım Aktaş
