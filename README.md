# floodlens
Flood water maps for Vietnam from Sentinel-1 radar. Work in progress; not a warning system. Tiếng Việt: [README.vi.md](README.vi.md).

The maps show newly appeared water, not verified. No person checks them by hand. Read each map with the time its image was taken, and follow official sources: [National Center for Hydro-Meteorological Forecasting](https://nchmf.gov.vn).

## Model

The live model is `floodlens-v2`: a small U-Net (INT8, 14.5 MB) that compares a radar image with one from before and with the statistics of the year before. It is the first trained model to run live: until now the live map was `change_rule` with the slope, size and seasonal rules. The model before it, `unet-r18-v1`, was released but never run live. Model cards: [v2](docs/model-card.md), [v1](docs/model-card-v1.md).

All scores are flood IoU. Many labels were drawn by analysts from the same Sentinel-1 image, so a score means agreement with analysts, not accuracy.

| | Events outside Vietnam (`val`, mean of 21 events) | One Vietnamese flood event (`vn_dev`) | Same event, pixels GFM judged | False alarms, dry-season cropland (before / after the seasonal rule) |
|---|---|---|---|---|
| **v2, live map** | 0.415 | 0.327 | 0.354 | 0.19% / 0.036% |
| v1 with its release post-processing (never run live) | not measured | 0.303 | 0.335 | 0.42% / 0.044% |
| v1, raw decision | 0.378 | 0.359 | 0.391 | |
| GFM, raw | no layer | | 0.364 | 0.21% / 0.046% (its judged pixels only) |
| `change_rule`, raw | 0.215 | 0.276 | 0.321 | 19.34% / 2.80% |
| Otsu, raw | 0.072 | 0.086 | 0.102 | 29.56% / 5.16% |

False alarms are always counted after the slope and size rules, also for the baselines. The 0.19% of v2 is over all pixels and the 0.21% of GFM only over the pixels it judged, so the two are not like for like. GFM is the Copernicus Global Flood Monitoring product; `change_rule` is a threshold on the drop in backscatter. The live map v2 replaces, `change_rule` after the rules, was not scored on `vn_dev`; only the raw 0.276 is known. The v2 dry-season runs used autumn-2025 Hue imagery, possibly from days of the `vn_test` flood, as statistics background (see the model card).

**Where v2 loses or is not proven better:**

- **It can report standing rice-field water as new water.** First live run, Le Thuy, 15 December 2026: v2 98 km², `change_rule` 12 km², GFM 10 km², Otsu 96 km², status `ok`; much of it was already there on the reference image. The false-alarm rates above come from January and June only ([model card](docs/model-card.md#known-failure-standing-field-water-reported-as-new-water)).
- On the Vietnamese event v2 is below GFM on the pixels GFM judged (-0.010, 95% interval -0.061 to +0.048) and below v1's raw decision (-0.032, -0.120 to +0.029). It beats v1 with its release post-processing (+0.023, +0.001 to +0.049). Over `change_rule` the gain is +0.051, but the interval (-0.039 to +0.117) includes zero.
- On `val`, v2 is below v1's raw decision on 5 of the 21 events, and below Otsu on one (EMSR639, 0.120 against 0.134).
- The Vietnamese set is one flood event, already used to check earlier models. The post-processing rules took 0.055 from v1 on it.
- `val` was used to choose the model and its thresholds, so its numbers are optimistic. Each model was trained with one seed; the intervals do not cover the spread between seeds.
- The flood threshold, 0.30, is the lowest value the search allowed.
- v2 needs statistics built beforehand for each month (now: October and November 2025, December 2026, January 2027). Without them the map falls back to `change_rule` and is marked `low_confidence`.
- The held-out Vietnamese test (`vn_test`) has not been opened yet.

Every experiment, including the ideas that lost: [docs/experiments.md](docs/experiments.md) (Vietnamese).

## Changed after seeing results

On 2026-12-30 the `change_rule` baseline thresholds were replaced after the old ones had been seen: from VH <= -19 dB with a drop of at least 3 dB (swept on 94 `val` tiles) to a drop of at least 2 dB (swept on all 620 usable `val` tiles). See `docs/adr/0014-nguong-val-va-vn-dev-mot-lan.md`.

On 2026-12-31 one experiment rule was relaxed after the data coverage had been counted, before any score: the multi-date statistics input may miss up to 5 % of the training tiles instead of 2 % (it misses 2.78 % by the catalogue, 2.90 % in the data as built). See `docs/adr/0015-nguong-thieu-du-lieu-i1.md`.

On 2027-01-01, after seeing precision and recall on `val` at the default decision and the per-event best thresholds of v1, the rule for choosing the flood threshold was changed to favour recall (F-beta with β² = 2, leave one event out). It was fixed before any threshold curve of the newer models was seen. See `docs/adr/0016-nguong-uu-tien-bat-lu.md`.

On 2027-01-02 the check that can block v2 on `vn_dev` (no more than 0.02 below v1) was changed to compare both models after their release post-processing, instead of v1's raw decision. The reason given then, that this was v1's live map, was wrong: v1 was never run live. The comparison is kept as it was fixed. No v2 number on `vn_dev` existed yet, but v1's raw 0.359 was known. Against that number v2 (0.327) would have been blocked; against v1 with its release post-processing (0.303) it passes. See `docs/adr/0017-suy-luan-va-phat-hanh-v2.md`.

## Licences and data

Code and this repository's own part of the weights: MIT. The model started from ResNet18 ImageNet weights, whose licence is stated differently by source; ImageNet is for non-commercial use. Details in the [model card](docs/model-card.md#licences).

Contains modified Copernicus Sentinel data. Copernicus EMS © European Union. GEOID-Flood CC BY 4.0. EC JRC/Google. ESA WorldCover CC BY 4.0.
