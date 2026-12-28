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

Two tiles "overlap" when their footprints share area; touching edges do not count.
