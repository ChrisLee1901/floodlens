# floodlens
Flood water maps for Vietnam from Sentinel-1 radar. Work in progress; not a warning system.

## Changed after seeing results

On 2026-12-30 the `change_rule` baseline thresholds were replaced after the old ones had been seen: from VH <= -19 dB with a drop of at least 3 dB (swept on 94 `val` tiles) to a drop of at least 2 dB (swept on all 620 usable `val` tiles). See `docs/adr/0014-nguong-val-va-vn-dev-mot-lan.md`.

## Model

The current model, its scores beside the baselines and its limits: [docs/model-card.md](docs/model-card.md).

## Data

Contains modified Copernicus Sentinel data. Copernicus EMS © European Union. GEOID-Flood CC BY 4.0. EC JRC/Google. ESA WorldCover CC BY 4.0.
