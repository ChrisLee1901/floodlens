# Data

## Source

[GEOID-Flood](https://huggingface.co/datasets/links-ads/geoid-flood) `v1.1` (commit `5952ee373f64fdb2a8f45705d78e78d44a62afcd`), main tree `geoid-flood/`, CC BY 4.0. Contains modified Copernicus Sentinel data; Copernicus EMS © European Union.

Not committed. Download into `runs/cache/`:

```bash
for f in tile_catalog.parquet data_tiles_s256_st128.csv; do
  curl -fL --create-dirs -o runs/cache/$f https://huggingface.co/datasets/links-ads/geoid-flood/resolve/v1.1/geoid-flood/$f
done
```

| File | Bytes | SHA-256 |
|---|---|---|
| `tile_catalog.parquet` | 703,922 | `8599287a1a8cffc73014938a72698acd360414e47fbc54cdaa953b4ce3ab0e6d` |
| `data_tiles_s256_st128.csv` | 356,852,442 | `9c29ff58f56ec9a79fbb666815d19801d125ce2ff1f53e401c68925fa36ebd7d` |

## `splits.csv`

Written by `scripts/make_splits.py`; do not edit by hand. These are this repo's splits, not GEOID-Flood's (their `train` contains Vietnam tiles). Rules: `docs/superpowers/plans/phases/00-shared.md`.

`tile` is `<event_id>-<tile_id>-<bbox_id>`; `minx..maxy` is the lon/lat bounding box. Tiles that are in no set are not listed.

`rank` is filled for `train` and `val` only: the position in a round-robin over activations (one tile per activation per turn, activations in SHA-256 order of `event_id`). Taking `rank < N` gives a subset balanced across activations, as far as each activation still has tiles.

Each activation contributes at most 60 tiles, picked alternately from the wettest and the driest end. So `val` is a wet/dry-interleaved sample under the cap, not a natural sample of its activations: do not read its class shares as real-world shares. "Wet" means `positive_proportion`, which counts permanent water as well as flood.

`train` only takes tiles whose mean `valid_proportion` over the 16 non-overlapping chips (`s1rtc`, post) is at least 0.10 (`docs/adr/0002-loc-nhan-train.md`). `val` and the Vietnam sets are not filtered.

| `split` | `reason` | Tiles |
|---|---|---|
| `train` | | 3000 (176 activations) |
| `val` | | 687 (25 activations) |
| `vn_test` | | 25 |
| `vn_agree` | | 232 |
| `vn_dev` | | 51 |
| `dropped` | `low_valid_label` | 751 (train activations only) |
| `dropped` | `vn_test_duplicate` | 8 |
| `dropped` | `overlaps_vn_test` | 48 |
| `dropped` | `vn_other_event` | 19 |
| `dropped` | `near_vietnam` | 0 (no other activation near Vietnam) |

### `splits_extra.csv`

3,000 more training tiles for experiment E1 (Phase 2B), written by the same script. Same columns, `split` is `train_extra`. They continue the round-robin of `train` (`rank` 3000 to 5999) with the cap per activation raised from 60 to 120 tiles, `train` included. No new activation, no tile of `splits.csv`, none touching `val` or a Vietnam tile. `splits.csv` is unchanged.

Two tiles "overlap" when their footprints share area; touching edges do not count.

## GFM (Copernicus Global Flood Monitoring)

Used to drop flooded passes from the dry-season sets and, later, as a baseline. Read by `scripts/fetch_gfm.py`: asset `ensemble_flood_extent` (0 not flooded, 1 flood, 255 no data) and `exclusion_mask` (1 = not assessed, where the flood layer still says 0; those pixels become 255). Both 20 m Equi7, warped to the area's 10 m grid with nearest neighbour from the anonymous STAC `https://stac.eodc.eu/api/v1`, collection `GFM`. No account or token.

Terms, read 2026-12-29:

- [EODC wiki, Terms and Conditions](https://extwiki.eodc.eu/GFM/Terms_and_conditions): GFM data are subject to the Copernicus Emergency Management Service [terms of service](https://global-flood.emergency.copernicus.eu/terms-of-service/); "data are mentioned to be freely and fully open access, therefore GFM data can be used for commercial purposes as long as the source of the data (CEMS) is acknowledged."
- The terms-of-service page itself needs JavaScript and was not read directly.
- Credit line when we publish GFM-derived figures or maps: "Contains modified Copernicus Emergency Management Service information [year]".

## `dry_passes.csv`

Written by `scripts/make_dry_passes.py` and committed before any prediction was run. One pass per month (January and June; February too where an area needs three), the one nearest the 15th that passes all of:

- Sentinel-1 covers at least 90% of the area;
- it has an earlier pass of the same orbit 12-60 days before;
- GFM has items for it and its layer has data on at least 50% of the grid (GFM leaves out the sea);
- GFM flood pixels are at most 0.5% of the pixels it judged, that is after its exclusion mask (which leaves only 30-41% of the footprint). Above that the pass counts as "GFM reports flood". See `docs/adr/0005-loc-gfm.md`.

A pass without a GFM item is not used; any other GFM read error stops the script. Every pass that was looked at and turned down is in `dry_rejected.csv`, with its shares and reason. Rejected for flood (flood share of judged pixels):

| Set | Rejected passes |
|---|---|
| `dry_train` | le-thuy 2025-01-05 5.26%, 2025-01-13 2.71%, 2025-01-17 1.41% |
| `dry_eval` | quang-nam 2026-01-15 1.60%; le-thuy 2026-01-06 7.22%, 01-08 9.71%, 01-12 7.54%, 01-18 2.61%, 01-20 1.24%, 01-24 1.21% |

**`dry_fp` is likely optimistic, above all for GFM.** GFM both filtered these dates and is one of the baselines: dates on which it raises many alarms were removed, so its false-alarm rate on the remaining dates is capped by construction. State this next to the numbers.

**Statistics background of the v2 runs.** Models with the multi-date statistics (v2) also read up to 8 earlier passes of the same orbit for each `dry_eval` pass. Over Hue these include autumn 2025: 2025-10-23 and 2025-12-10 for `hue_20260115`, 2025-10-26 and 2025-12-19 for `hue_20260617`. 15 of the 25 `vn_test` cells are in Hue, and 2025-10-26 may be a "before" image of `vn_test` (not checked; GEOID-Flood dates that event from 2025-10-25, so the pass may already show some flooding). No `vn_test` label or score was used. Any `dry_fp` of v2 must carry this note.

What "dry" means here:

- GFM judged 86-90% of the cropland but only 30-41% of its footprint.
- "Dry" means GFM reports at most 0.5% flood. It is not verified: nobody checked these passes by hand.
- Cropland GFM did not judge is background in `dry_train` labels and could hide water.
- When scoring the GFM baseline, leave its 255 pixels out of its denominator, and also report every method on the same GFM-judged cropland.

In `dry_train` labels, pixels GFM calls flood are ignored (255), never background (`floodlens.dry.label`).

## Auxiliary layers

JRC Global Surface Water occurrence (`jrc-gsw`, permanent water above 50), ESA WorldCover 2021 (`esa-worldcover`, cropland 40), slope from Copernicus DEM GLO-30 (`cop-dem-glo-30`) and one "often water-dark" mask per month December-August from Sentinel-1 RTC (`docs/adr/0006-mat-na-theo-thang.md`), all on the area's 10 m grid. `scripts/build_aux.py` builds them into `runs/prebuilt/`; `floodlens.context.load` downloads the published copy named in `configs/prebuilt.toml` and checks its SHA-256. Credit: EC JRC/Google; ESA WorldCover CC BY 4.0; Copernicus DEM © DLR/Airbus, provided under COPERNICUS by the European Union and ESA; contains modified Copernicus Sentinel data.
