# Find every pallet without GPS: AI indoor positioning in a ray-traced warehouse twin

**Everything here is simulation.** The warehouse is fictional (a 120 × 60 × 12 m logistics building of the kind found in
Otay Mesa-style industrial parks, San Diego). No company, site, operator or product is represented. No hardware or field
measurements were made.

<p align="center"><img src="09_figures/fig1_cdf.png" width="720"></p>

## What it does

1. **Builds a warehouse digital twin.** A parametric Python model (`01_cad/build_warehouse.py`) generates the shell, 6
   back-to-back high-bay rack pairs (5 levels, 10 m uprights), 3,416 pallets (cardboard / metal / liquid loads),
   dock doors and a glass office. It exports per-material meshes (STL) that can be opened in any CAD tool. It is not
   a SolidWorks model; the brief allowed either.
2. **Ray-traces it with NVIDIA Sionna RT** at 3.7 GHz, 100 MHz. 8 ceiling access points (4×4 arrays) receive an uplink
   sounding signal from 8,314 tag positions (floor, rack faces, deep in the flue between back-to-back racks). Up to 4
   bounces, with diffraction and refraction through goods. Materials are ITU concrete, metal, wood and glass, plus
   bulk "cardboard goods" and "bottled liquid" dielectrics.
3. **Compares positioning methods** on 1,804 tags in **held-out aisles** (the split is by aisle, not random, so no
   test tag has a training neighbour 1 m away):
   - **TDoA**: time difference of arrival, least-squares multilateration;
   - **AoA**: angle of arrival, triangulating the strongest-path direction from each AP;
   - **RSSI kNN**: signal-strength fingerprinting;
   - **AI**: a 0.44 M-parameter network. A small CNN encodes each AP's channel image, a 2-layer transformer combines
     the 8 APs, and the network outputs the 3D position plus a per-link line-of-sight flag;
   - **AI-assisted TDoA**: TDoA weighted by the AI's line-of-sight estimate.
4. **Changes the warehouse** and measures what that does to the AI:
   - day 1: 30 % of pallets moved;
   - day 2: a new rack pair goes up;
   - day 3: forklifts parked in the aisles.
   Each changed building is ray-traced again. Three ways of updating the model are compared: few-shot retraining,
   a cheap "channel-charting-style" update (40 labelled anchors plus unlabelled forklift-pass trajectories plus
   day-0 replay), and a full re-survey.

## Results (day 0, 1,804 held-out tags, horizontal error)

| Method | Median | 90th percentile | Line of sight to ≥ 3 APs (n = 494): median / p90 | Fewer than 3 (n = 1,310): median / p90 |
|---|---|---|---|---|
| TDoA | 8.19 m | 24.07 m | 8.35 / 17.54 m | 8.08 / 25.09 m |
| RSSI kNN | 13.44 m | 31.72 m | 11.85 / 34.11 m | 13.90 / 30.15 m |
| **AoA** | **1.95 m** | 9.52 m | **0.36 / 1.19 m** | 4.18 / 11.54 m |
| **AI** | 3.30 m | **8.53 m** | 1.86 / 3.99 m | 4.31 / **9.34 m** |
| AI-assisted TDoA | 8.04 m | 24.07 m | 8.03 / 17.26 m | 8.06 / 25.06 m |

What this shows, stated plainly:

- **AoA wins the typical case.** With a clear view of 3 or more APs it is sub-metre (0.36 m median).
- **The AI wins the worst case.** It has the smallest 90th-percentile error overall (8.5 m vs 9.5 m). It is much
  better in the flue between back-to-back racks: p90 16.2 m vs 31.2 m for AoA (n = 136). Most tags (73 %) see fewer
  than 3 APs directly.
- **Nothing here is sub-metre everywhere.** The 6G sub-metre target is met only where there is line of sight.
- **Vertical position (which shelf level) is essentially unsolved.** The AI picks the right level for 27 % of tags
  (chance is 20 %); AoA manages 36 %. All 8 APs hang at the same height (11 m), so there is little vertical
  geometry to work with. A few APs mounted low on the walls would be the first thing to try.
- **TDoA is weak in this layout**, and AI weighting did not rescue it. Two straight rows of APs give poor geometry,
  and the strongest early paths are often reflections off rack steel. The solver is a plain multi-start least
  squares. A better-conditioned AP layout or a solver with a position prior would likely do better; I did not tune it.
- Line-of-sight classifier: 91 % accuracy on day 0, 85 % after the layout changes.
- Inference: 12.1 ms per tag on the GPU (RTX 4070 laptop, PyTorch, batch 1) and 15.8 ms on the CPU. Not optimised.

<p align="center"><img src="09_figures/fig2_conditions.png" width="720"></p>
<p align="center"><img src="09_figures/fig3_error_map.png" width="720"></p>

## When the warehouse changes

AI 90th-percentile horizontal error on the held-out aisles (median in brackets). Each day is cumulative and each
changed building is ray-traced again.

| Update | New labels | Day 1: 30 % of pallets moved | Day 2: new rack pair | Day 3: forklifts in aisles |
|---|---|---|---|---|
| None (day-0 model) | 0 | 8.20 m (3.23) | 8.18 m (3.53) | 8.44 m (3.58) |
| Few-shot, 1 % of positions | 65 | 8.11 m (3.15) | 8.23 m (3.52) | 8.56 m (3.54) |
| Few-shot, 10 % | 650 | 8.43 m (3.15) | 8.01 m (3.40) | 8.23 m (3.48) |
| Cheap update: 40 anchors + 3,856 unlabelled forklift-pass pairs | 40 | 8.31 m (3.21) | 7.86 m (3.60) | 8.03 m (3.87) |
| Full re-survey, trained from scratch | ~6,500 | 8.28 m (3.45) | 7.60 m (3.57) | 8.50 m (4.26) |

Day 0 for reference: 8.53 m (3.30).

**The drift problem I set out to fix did not show up in this simulation.** The day-0 model is still within ±0.3 m
of its day-0 accuracy after all three changes, and no update method changes the picture by more than about 0.6 m.
Even a full re-survey is not clearly better. I think there are two reasons. First, the error is dominated by
geometry (too few line-of-sight APs, no vertical spread), not by the layout details the model learned. Second, the
strongest paths seen by the ceiling APs come mostly from the parts that did not change: rack steel, walls and roof.
So this setup does not show whether channel charting helps. A layout with better baseline accuracy, or larger
changes (whole aisles reconfigured, metal goods replacing cardboard), would be needed to test that properly.
Single seed; differences under ~0.3 m should be treated as noise.

<p align="center"><img src="09_figures/fig4_drift.png" width="720"></p>

## Video

<p align="center"><img src="09_figures/video_still.jpg" width="720"></p>

`10_video/p5_warehouse_positioning_real.mp4` is 60 s long and rendered in Blender Cycles. It uses the same warehouse
geometry as the ray tracing, and all numbers come from the same results files.
- The scene sizes are correct; the textures and lighting are artistic.
- The tag examples are random held-out tags, not picked to flatter any method.
- The radio "beams" shown are illustrative. The positioning results come from the ray-traced channels, not from
  the picture.

## Reproduce

```bash
python 01_cad/build_warehouse.py        # layouts day0..day3, meshes, tag positions
python 04_dataset/make_dataset.py       # Sionna RT, per day
python 05_classical/baselines.py
python 06_ai/train_eval.py              # --retrain to train from scratch
python 07_drift/drift.py
python 09_figures/make_figures.py
python 10_video/prep_video_data.py
blender -b -P 10_video/make_clip_real.py -- --pct 67 --samples 32 --fstep 2
python 10_video/composite.py --real
```

Seeds are fixed in `config.yaml`. Versions are logged by `common/versions.py`.

## Limitations

- Ray tracing at 3.7 GHz with bulk dielectric goods is a model, not a measurement. Real pallets are not homogeneous
  blocks.
- One building, one AP layout, one frequency. The held-out aisles are in the same building as the training aisles.
- The tag is an ideal isotropic antenna (the optional HFSS tag antenna and ambient-IoT parts of the brief are not done).
- Clock offsets are modelled as Gaussian (2 ns per AP). Multipath-free synchronisation is assumed for TDoA.

## Licence and data

Code: MIT. The warehouse is synthetic; no external data was used.
