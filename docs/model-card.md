# Model card: floodlens-v2

Water segmentation from Sentinel-1 images: one before, one after, and the year before them. It is a research model for a personal project, **not a warning system**. It is the first trained model to run live, and replaces `change_rule` with the slope, size and seasonal rules. The previous model, [unet-r18-v1](model-card-v1.md), was released but never run live.

- **Release:** [`model-floodlens-v2`](https://github.com/ChrisLee1901/floodlens/releases/tag/model-floodlens-v2). Live model: `model-int8.onnx` (14.5 MB, SHA-256 `77bb03957a72a12eb89fa2fd6353e1e02a55f152d89ac4a78409393d9cb6b63a`). Also published: `model-fp32.onnx` (57 MB, SHA-256 `044f35c7c950edd7094c77ce7f494e2ea8aaeeab36305f20ef81c1e449bab404`).
- **Architecture:** U-Net with a ResNet18 encoder, ONNX opset 17, INT8 static quantization (per channel). Same as v1 except for the input.
- **Input:** `[N, 8, 512, 512]` float32. Channels 1-4 are those of v1: `pre_vv, pre_vh, post_vv, post_vh` in dB, clipped to -35..5, then standardised per band. Channels 5-8 compare the "after" image with the median of 4 to 8 passes of the same orbit, 12 to 365 days before the start of the month of that image: `diff_vv, diff_vh` (dB, clipped to -10..10) and `z_vv, z_vh` (the same in standard deviations, clipped to -5..5), each spread over -2..2, missing values 0. One implementation: `src/floodlens/preprocess.py`. **Output:** `[N, 3, 512, 512]` logits (land, permanent water, flood).
- **Training record:** [public Kaggle notebook](https://www.kaggle.com/code/danhthin/floodlens-sweep-b), run `i1_full` (the notebook is shared with other runs), code at commit `fee1d62`, seed 0, 20 epochs, two T4.

## Data

- 2,481 `train` tiles and 128 dry-season tiles; 620 `val` tiles. These are the tiles of v1 minus 74 `train` tiles (2.9%) that have no multi-date statistics. **No Vietnamese flood event is in `train` or `val`.** The 128 dry-season tiles are Vietnamese: images of quang-nam, quang-ngai and le-thuy from 2025, screened as dry with GFM (which judges only part of each swath) and labelled from JRC permanent water.
- Labels: [GEOID-Flood](https://huggingface.co/datasets/links-ads/geoid-flood) (CC BY 4.0), from Copernicus EMS `observedEvent` polygons. Where a label was drawn from the same Sentinel-1 image, a score means agreement with the analyst, not accuracy.
- Images: Sentinel-1 RTC from Microsoft Planetary Computer. Contains modified Copernicus Sentinel data. Copernicus EMS © European Union. Permanent water from EC JRC/Google; cropland from ESA WorldCover (CC BY 4.0).
- Splits: `data/splits.csv`.

## Licences

- Code and this repository's own part of the weights: MIT (see `LICENSE`); the data attributions above still apply.
- The encoder started from ResNet18 ImageNet weights. Their licence is stated differently by source: `other` on smp-hub (the file is torchvision's), BSD-3-Clause for timm's copy, and torchvision says weights may carry conditions of the dataset they were trained on. ImageNet is for non-commercial use. This is a disclosure, not legal advice: check it before any commercial use.

## Results

### Mean flood IoU per event on `val` (21 events, none in Vietnam)

`val` was used to choose the input, the flood threshold and the post-processing, and the thresholds of `change_rule`, so these numbers are optimistic. The `val` tiles have no GFM layer.

| | `val_macro` | v2 map minus this, 90% interval |
|---|---|---|
| **v2 INT8, live map** | 0.415 | |
| v2 INT8, raw argmax | 0.414 | +0.001 (-0.008 to +0.009) |
| v1 INT8, raw argmax | 0.378 | +0.037 (+0.018 to +0.058) |
| `change_rule`, raw | 0.215 | +0.200 (+0.159 to +0.240) |
| Otsu, raw | 0.072 | +0.343 (+0.277 to +0.400) |

v1 with its release post-processing was never scored on `val`. The intervals resample events; they do not cover the spread between training seeds (one seed per model). Pooled over pixels, raw argmax INT8 scores 0.464 (95% interval 0.423 to 0.503), v1 0.444, `change_rule` 0.220, Otsu 0.086. Where the gain came from, and the ideas that lost: [`docs/experiments.md`](experiments.md).

### One Vietnamese flood event (`vn_dev`, 47 tiles, EMSR754)

Flood IoU pooled over pixels, 95% bootstrap intervals over tiles, from [`experiments/evaluate_v2-i1_full.json`](../experiments/evaluate_v2-i1_full.json). "Live map" and "release post-processing" are after slope, size and permanent water rules; the seasonal rule is off. The live map v2 replaces, `change_rule` after the rules, was not scored here: only raw `change_rule` was.

| | All pixels | Precision / recall | Pixels GFM judged |
|---|---|---|---|
| **v2 INT8, live map** | 0.327 (0.226 to 0.409) | 0.49 / 0.49 | 0.354 (0.243 to 0.441) |
| v2 FP32, argmax, same rules | 0.324 (0.218 to 0.411) | 0.54 / 0.45 | 0.355 (0.240 to 0.447) |
| v1 INT8, release post-processing (never run live) | 0.303 (0.192 to 0.392) | 0.57 / 0.39 | 0.335 (0.214 to 0.430) |
| v1 INT8, raw decision | 0.359 (0.232 to 0.443) | 0.57 / 0.49 | 0.391 (0.254 to 0.477) |
| GFM, raw | not comparable | | 0.364 (0.235 to 0.442) |
| `change_rule`, raw | 0.276 (0.177 to 0.353) | 0.41 / 0.45 | 0.321 (0.210 to 0.399) |
| Otsu, raw | 0.086 (0.050 to 0.131) | 0.09 / 0.77 | 0.102 (0.056 to 0.155) |

What this does and does not show:

- v2 beats v1 with its release post-processing by 0.023 (95% interval +0.001 to +0.049). Against v1, GFM and `change_rule` this is the only difference whose interval excludes zero, and barely.
- **v2 is below v1's raw decision** by 0.032 (-0.120 to +0.029). The release rule blocks a model more than 0.02 below v1, so against the published 0.359 v2 would have been blocked. The rule was changed to compare both models after their release post-processing before any v2 number on `vn_dev` existed, but after 0.359 was known. The reason given then, that this was v1's live map, was wrong (ADR 0017).
- **v2 is below GFM** by 0.010 on the pixels GFM judged (-0.061 to +0.048).
- v2 is above `change_rule` by 0.051 (-0.039 to +0.117): not shown to be better here.
- The post-processing rules took 0.055 from v1 on this event (recall 0.49 to 0.39), while on `val` the threshold and the rules together change v2 by only +0.001. They were not changed after that was seen, because `vn_dev` may only block a model.

It is one flood event, many tiles are neighbours, so the intervals are probably too narrow (ADR 0007). Earlier models had been scored on it four times, so it is not a fresh test.

### False alarms on dry-season cropland (`dry_fp`, 8 passes)

Before and after the seasonal rule, from [`experiments/tune-i1_full.json`](../experiments/tune-i1_full.json), [`infer_v2-i1_full.json`](../experiments/infer_v2-i1_full.json) and [`dry_fp-v1.json`](../experiments/dry_fp-v1.json):

| Method | `dry_fp_raw` | `dry_fp_final` |
|---|---|---|
| **v2 INT8, live map** | 0.19% | 0.036% |
| v2 INT8, argmax | 0.09% | 0.011% |
| v1 INT8, release post-processing | 0.42% | 0.044% |
| `change_rule` | 19.34% | 2.80% |
| Otsu | 29.56% | 5.16% |
| GFM (its judged pixels only) | 0.21% | 0.046% |

The lower flood threshold doubles v2's false alarms. On the pixels GFM judged, only v2 argmax was measured (0.10% and 0.009%), so the live v2 map cannot be compared with GFM like for like.

This is not a clean test. Six of the 8 passes are the same three areas the model saw in dry-season training, one year later; Hue was never trained on (v2 argmax 0.014% raw there). The same passes were used as a gate for v2. GFM screened which dates count as dry and is itself a baseline, so these rates, GFM's most of all, are probably optimistic. Only cropland is counted.

**Autumn-2025 passes in the background.** The v2 runs on these passes, which were gates for v2, used Sentinel-1 passes of Hue from autumn 2025 to compute its statistics: `hue_20260115` uses 2025-10-23 and 2025-12-10, `hue_20260617` uses 2025-10-26 and 2025-12-19. 15 of the 25 `vn_test` cells are in Hue. The pass of 2025-10-26 may be a "before" image of `vn_test` (not checked), and GEOID-Flood dates that flood event from 2025-10-25, so it may already show some flooding. No `vn_test` label or score was used, and no model was trained on these passes.

**`vn_test`: not opened yet.** No label or score of it was used, but autumn-2025 passes over Hue, where 15 of its 25 cells are, served as statistics background for `dry_fp` (see above).

## Correct use

- Read the output as "newly appeared water, not verified", with the image acquisition time and a link to official sources.
- Apply the post-processing stored in `models/production.json`: temperature 1.5, flood threshold 0.30, slope at most 5°, area at least 0.5 ha, permanent water, seasonal rule.
- **The model needs statistics built beforehand for each area, orbit and month.** They exist for October and November 2025, December 2026 and January 2027. In any other month, or when they cover less than 90% of the valid pixels, the map is `change_rule` with status `low_confidence` and reason `aux_missing`.
- A missing or broken image is `no_data` or `low_confidence`, never "no flood".
- No person checks the maps by hand.

## Known failure: standing field water reported as new water

Found on 2027-01-02, after the release, on the first live run (Le Thuy, one area, no ground truth). The pass of 15 December 2026 gave **98.0 km²** of new water with status `ok`; `change_rule` on the same pass gave 12.4 km², GFM 10.0 km², Otsu after the same rules 96.0 km². About 88 km² of the v2 area is cropland (ESA WorldCover). Optical images of 5 and 8 December show open water on 92-94% of the clear pixels of the v2 area, and most of it was already dark on the 3 December reference: it had not newly appeared. v2 follows "darker than the one-year median" more than "changed since the reference". On other December passes before the seasonal rule starts (20 December) v2 gave between 7.5 and 71 km².

The dry-season false-alarm passes are all from January or June, so the rates above say nothing about September to 19 December. Do not read a v2 map of those months as newly appeared water. Nothing publishes v2 maps yet; this has to be settled, by a rule fixed in an ADR and tested on other data, before anything does. The model and threshold were not changed after seeing this.

## Where it goes wrong

- On `vn_dev` it misses about half of the labelled flood, and about half of its flood pixels are not in the label.
- The flood threshold was chosen to favour finding flood over avoiding false alarms (F-beta, β² = 2, ADR 0016). The chosen value, 0.30, is the lowest the search allowed, so the best value by that measure may be lower.
- Some events do much worse than the mean: on `val` the live map scores 0.02 on EMSR359 and 0.09 on EMSR659. It is below v1's raw decision on 5 of the 21 events, and on one, EMSR639, Otsu beats it (0.134 against 0.120).
- The seasonal rule could not be tested on `val`. Between 20 December and 31 August, real flooding on often-flooded cropland may show as "seasonal water".

Known limits of C-band radar, **not measured for this model**: water among buildings or under vegetation can be missed; smooth dry surfaces and radar shadow can look like water; a flood that has drained before the satellite passes is invisible.

## Cost of a run

Four areas on a standard GitHub runner (4 CPUs), five runs: 3.2 to 4.9 minutes, median 3.5; peak memory 3.5 to 3.9 GB ([`experiments/runner-timing-v2.json`](../experiments/runner-timing-v2.json)).
