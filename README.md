<div align="center">

# Warehouse AI Positioning Twin

### Locating pallets without GPS: ray-traced 5G/6G positioning in a warehouse digital twin, AI vs. classical methods

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Sionna RT](https://img.shields.io/badge/NVIDIA%20Sionna%20RT-2.2.1-76B900?logo=nvidia&logoColor=white)](https://nvlabs.github.io/sionna/)
[![Blender](https://img.shields.io/badge/Blender-Cycles-F5792A?logo=blender&logoColor=white)](https://www.blender.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Simulation only](https://img.shields.io/badge/data-simulation%20only-lightgrey)](#scope-and-limitations)

<img src="docs/preview.gif" width="720" alt="Animated preview: warehouse exterior, tag links to ceiling access points, and a held-out tag with each method's estimate">

<sub>Preview of the 60 s explainer video. <a href="10_video/p5_warehouse_positioning_real.mp4">Watch the full video (MP4, 1080p)</a>.</sub>

</div>

---

## Overview

GPS does not work indoors. A warehouse full of steel racks and stacked goods is one of the hardest places for
radio positioning, because most tags have no clear line of sight to the access points. This project builds a
**fictional 120 × 60 × 12 m warehouse**, ray-traces the 3.7 GHz radio channel from **8,314 tag positions** to
**8 ceiling access points** with NVIDIA Sionna RT, and compares four ways of finding the tags:

| Method | Idea |
|---|---|
| **TDoA** | Time difference of arrival with least-squares multilateration |
| **AoA** | Angle of arrival: triangulate the strongest-path direction seen by each AP's 4×4 array |
| **RSSI kNN** | Signal-strength fingerprinting |
| **AI** | 0.44 M-parameter network: a per-AP CNN encoder plus a 2-layer transformer across APs. It outputs the 3D position and a per-link line-of-sight flag |

It then **changes the warehouse** (pallets moved, a new rack pair, forklifts in the aisles), ray-traces each new
layout, and tests whether the AI model needs updating.

> **Simulation only.** The warehouse, layouts and tags are synthetic. No company, site or product is represented,
> and no hardware or field measurements were made.

## Key results

Results on 1,804 tags in **held-out aisles** (the split is by aisle, so no test tag has a training neighbour
1 m away). Errors are horizontal.

<table>
<tr>
<td align="center"><b>1.95 m</b><br><sub>AoA median error<br>(0.36 m with line of sight to ≥ 3 APs)</sub></td>
<td align="center"><b>8.5 m</b><br><sub>AI 90th-percentile error<br>best worst-case of all methods</sub></td>
<td align="center"><b>2×</b><br><sub>AI beats AoA in the flue<br>between back-to-back racks (p90)</sub></td>
<td align="center"><b>±0.3 m</b><br><sub>AI accuracy change after<br>three days of layout changes</sub></td>
</tr>
</table>

| Method | Median | 90th percentile | ≥ 3 APs in line of sight (n = 494)<br>median / p90 | < 3 APs in line of sight (n = 1,310)<br>median / p90 |
|---|---:|---:|---:|---:|
| TDoA | 8.19 m | 24.07 m | 8.35 / 17.54 m | 8.08 / 25.09 m |
| RSSI kNN | 13.44 m | 31.72 m | 11.85 / 34.11 m | 13.90 / 30.15 m |
| **AoA** | **1.95 m** | 9.52 m | **0.36 / 1.19 m** | 4.18 / 11.54 m |
| **AI** | 3.30 m | **8.53 m** | 1.86 / 3.99 m | 4.31 / **9.34 m** |
| AI-assisted TDoA | 8.04 m | 24.07 m | 8.03 / 17.26 m | 8.06 / 25.06 m |

<p align="center"><img src="09_figures/fig1_cdf.png" width="720" alt="CDF of horizontal positioning error for each method"></p>

**Findings**

- **AoA wins the typical case.** With a clear view of 3 or more APs it is sub-metre (0.36 m median).
- **AI wins the worst case.** It has the lowest 90th-percentile error overall, 8.5 m against 9.5 m for AoA. In the
  flue between back-to-back racks its p90 is 16.2 m, against 31.2 m for AoA (n = 136). This matters because 73 % of
  tags see fewer than 3 APs directly.
- **Nothing is sub-metre everywhere.** The 6G sub-metre target is met only where there is line of sight.
- **Shelf level is essentially unsolved.** The AI picks the right rack level for 27 % of tags (chance is 20 %), and
  AoA for 36 %. All 8 APs hang at the same height (11 m), so there is little vertical geometry. Adding a few APs
  low on the walls is the obvious next step.
- **TDoA is weak in this layout**, and weighting it by the AI's line-of-sight estimate did not rescue it. Two straight
  rows of APs give poor geometry, and the earliest strong paths are often reflections off rack steel. The solver is
  a plain multi-start least squares and was not tuned.
- **The line-of-sight classifier is 91 % accurate** on the original layout and 85 % after the layout changes.
- **Inference takes 12.1 ms per tag on the GPU** (RTX 4070 Laptop, PyTorch, batch 1) and 15.8 ms on the CPU. This is
  not optimised.

<p align="center">
<img src="09_figures/fig2_conditions.png" width="49%" alt="Error by line-of-sight condition">
<img src="09_figures/fig3_error_map.png" width="49%" alt="Map of positioning error across the warehouse">
</p>

## When the warehouse changes

The layout changes accumulate: each day builds on the previous one. Each new building is ray-traced again. Three
update methods are compared with doing nothing. The table gives the AI's 90th-percentile error, with the median in
brackets.

| Update | New labels | Day 1: 30 % of pallets moved | Day 2: new rack pair | Day 3: forklifts in aisles |
|---|---:|---:|---:|---:|
| None (day-0 model) | 0 | 8.20 m (3.23) | 8.18 m (3.53) | 8.44 m (3.58) |
| Few-shot, 1 % of positions | 65 | 8.11 m (3.15) | 8.23 m (3.52) | 8.56 m (3.54) |
| Few-shot, 10 % | 650 | 8.43 m (3.15) | 8.01 m (3.40) | 8.23 m (3.48) |
| Cheap update: 40 anchors + 3,856 unlabelled forklift-pass pairs | 40 | 8.31 m (3.21) | 7.86 m (3.60) | 8.03 m (3.87) |
| Full re-survey, trained from scratch | ~6,500 | 8.28 m (3.45) | 7.60 m (3.57) | 8.50 m (4.26) |

For reference, the AI's p90 on day 0 is 8.53 m (median 3.30 m).

**The expected drift did not appear in this simulation.** After all three changes, the day-0 model stays within
±0.3 m of its original accuracy, and no update method moves the result by more than about 0.6 m. Even a full
re-survey is not clearly better. Two likely reasons:
1. The error is dominated by geometry (too few line-of-sight APs, no vertical spread), not by layout details the
   model memorised.
2. The strongest paths reaching the ceiling APs come mostly from things that did not change: rack steel, walls and
   roof.

This setup therefore cannot show whether channel-charting-style updates help. That would need a layout with better
baseline accuracy, or larger changes such as whole aisles reconfigured or metal goods replacing cardboard. Results
are from a single seed, so treat differences under about 0.3 m as noise.

<p align="center"><img src="09_figures/fig4_drift.png" width="720" alt="AI error after each layout change, per update method"></p>

## Pipeline

```mermaid
flowchart LR
    A["Parametric warehouse<br/>01_cad · 4 layouts, STL meshes"] --> B["Ray tracing<br/>04_dataset · Sionna RT 3.7 GHz<br/>8 APs × 8,314 tags"]
    B --> C["Classical baselines<br/>05_classical · TDoA, AoA, RSSI kNN"]
    B --> D["AI model<br/>06_ai · CNN + transformer"]
    D --> E["Layout drift<br/>07_drift · few-shot, cheap update, re-survey"]
    C --> F["Figures<br/>09_figures"]
    D --> F
    E --> F
    F --> G["Explainer video<br/>10_video · Blender Cycles"]
```

| Stage | Details |
|---|---|
| **Digital twin** | `01_cad/build_warehouse.py`: shell, 6 back-to-back high-bay rack pairs (5 levels, 10 m uprights), 3,416 pallets (cardboard, metal and liquid loads), dock doors and a glass office. Exports meshes per material. |
| **Radio** | 3.7 GHz, 100 MHz. 8 ceiling APs with 4×4 arrays receive an uplink sounding signal. Up to 4 bounces, with diffraction and refraction through goods. Materials are ITU concrete, metal, wood and glass, plus bulk "cardboard goods" and "bottled liquid" dielectrics. |
| **Tags** | 8,314 positions on the floor, on rack faces and deep in the flue between back-to-back racks. Clock offsets are Gaussian (2 ns per AP). |
| **Drift** | Day 1: 30 % of pallets moved. Day 2: a new rack pair. Day 3: forklifts parked in the aisles. |

## Repository structure

```
.
├── 01_cad/            Parametric warehouse generator and the four layouts (day 0 to day 3)
├── 02_scene/          Quick scene renders for checking geometry
├── 04_dataset/        Sionna RT ray tracing: channels per tag, per day
├── 05_classical/      TDoA, AoA and RSSI kNN baselines, and their results
├── 06_ai/             AI model, training and evaluation
├── 07_drift/          Layout-change experiments and update strategies
├── 09_figures/        Figure scripts and the figures shown above
├── 10_video/          Blender Cycles scene, overlay compositor, final MP4
├── common/            Config, data loading, network geometry, plot style, version logging
├── post/              Write-up draft
├── config.yaml        Every parameter and seed
└── requirements.txt
```

## Getting started

**Requirements:** Python 3.12 and an NVIDIA GPU (the code also runs on the CPU, but the ray tracing is slow).
Blender 5.2 and ffmpeg are needed only for the video.

```bash
git clone https://github.com/fidel-makatia/warehouse-ai-positioning-twin.git
cd warehouse-ai-positioning-twin
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Reproduce the results.** Generated datasets are not committed; they are rebuilt from `config.yaml`.

```bash
python 01_cad/build_warehouse.py        # layouts day 0 to day 3, meshes, tag positions
python 04_dataset/make_dataset.py       # Sionna RT, per day
python 05_classical/baselines.py        # TDoA / AoA / RSSI kNN
python 06_ai/train_eval.py              # add --retrain to train from scratch
python 07_drift/drift.py                # layout-change experiments
python 09_figures/make_figures.py
```

**Render the video (optional):**

```bash
python 10_video/prep_video_data.py
blender -b -P 10_video/make_clip_real.py -- --pct 67 --samples 32 --fstep 2
python 10_video/composite.py --real
```

Seeds are fixed in `config.yaml`. `common/versions.py` logs the software and GPU versions.

## Scope and limitations

- **Simulation, not measurement.** Ray tracing at 3.7 GHz with bulk dielectric goods is a model. Real pallets are not
  uniform blocks.
- **One building, one AP layout, one frequency.** The held-out aisles are in the same building as the training
  aisles, so this does not test transfer to a new site.
- **Idealised tag and timing.** The tag antenna is an ideal isotropic radiator. TDoA assumes Gaussian clock offsets,
  with no other synchronisation error.
- **The video is illustrative.** Its geometry matches the ray-traced scene and every number comes from the results
  files. Textures, lighting and the drawn radio links are artistic.
- **Not done:** a designed tag antenna and ambient-IoT (battery-free) tags.

## Tech stack

| | |
|---|---|
| Radio propagation | [NVIDIA Sionna RT](https://nvlabs.github.io/sionna/) 2.2.1 (Mitsuba 3 / Dr.Jit) |
| Machine learning | PyTorch 2.6, scikit-learn |
| Geometry | Python, trimesh |
| Visualisation | Matplotlib, Blender 5.2 Cycles (OptiX), ffmpeg |

## License

Code is released under the [MIT License](LICENSE). The warehouse, layouts and all data are synthetic; no external
datasets were used.
