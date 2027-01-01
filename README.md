# floodlens
Flood water maps for Vietnam from Sentinel-1 radar. Work in progress; not a warning system.

## Changed after seeing results

On 2026-12-30 the `change_rule` baseline thresholds were replaced after the old ones had been seen: from VH <= -19 dB with a drop of at least 3 dB (swept on 94 `val` tiles) to a drop of at least 2 dB (swept on all 620 usable `val` tiles). See `docs/adr/0014-nguong-val-va-vn-dev-mot-lan.md`.

On 2026-12-31 one experiment rule was relaxed after the data coverage had been counted, before any score: the multi-date statistics input may miss up to 5 % of the training tiles instead of 2 % (it misses 2.78 %). See `docs/adr/0015-nguong-thieu-du-lieu-i1.md`.

On 2027-01-01, after seeing precision and recall on `val` at the default decision and the per-event best thresholds of v1, the rule for choosing the flood threshold was changed to favour recall (F-beta with β² = 2, leave one event out). It was fixed before any threshold curve of the newer models was seen. See `docs/adr/0016-nguong-uu-tien-bat-lu.md`.

## Model

The current model, its scores beside the baselines and its limits: [docs/model-card.md](docs/model-card.md).

## Data

Contains modified Copernicus Sentinel data. Copernicus EMS © European Union. GEOID-Flood CC BY 4.0. EC JRC/Google. ESA WorldCover CC BY 4.0.
