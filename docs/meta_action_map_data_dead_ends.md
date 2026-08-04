# Map/lane data: confirmed dead ends for PAI-AV and TruckDrive

`--use_lane` (in `src/meta_action/data_labeling.py`) requests lane-level meta-actions
(`left_lane_change`, `slightly_shift_left/right`, `turn_left/right`, etc. — the `Lane`
field the CoC-repair lateral check in `coc_agent.py` reads) and sets
`incl_vector_map=True` on trajdata's `UnifiedDataset`.

## PAI-AV: confirmed dead end

trajdata's PAI backend (`trajdata/dataset_specific/pai/pai_dataset.py`, around
lines 368-383) implements `cache_map`/`cache_maps` as literal no-op stubs (`return`
with nothing). There is no map/lane-graph feature anywhere in the PAI-AV dataset —
`features.csv` has no map row, only camera/lidar/radar/egomotion/calibration.

Consequently `incl_vector_map=True` fails outright once you actually try to build a
scene from real data:

```
ValueError: /opt/dlami/nvme/rod/datasets/pai_av_ood/trajdata_cache/pai/maps/<scene_uuid>.pb does not exist!
```

and `trajdata_cache/pai/maps/` never gets created at all — there's nothing to cache.

So `--use_lane` cannot ever produce real `Lane`-category output on real PAI-AV data,
regardless of local setup effort. This isn't a configuration or data-availability
problem to solve — it's structurally dead.

## TruckDrive: also dead

No map/lane-graph data exists in TruckDrive at all (confirmed via
`alpamayo-recipes/src/alpamayo/data/truckdrive.py` — only ego pose is exposed, no map).

## Why this matters

The entire `Lane`-category meta-action taxonomy, and therefore the existing CoC-repair
lateral consistency check as currently scoped, is effectively unexercisable against
real data from either dataset. Any reward built on it needs to either:

- (a) accept it only ever fires on the ego-only `Lateral` (steer: `SteerLeft` /
  `SharpSteerLeft` / `GoStraight` / etc.) category instead of `Lane` — this is
  populated and confirmed working, but semantically coarser (can't distinguish
  lane-change/nudge/turn types, only raw steering), or
- (b) find/build an actual map data source for one of the datasets.

**Default:** use ego-only meta-actions (Longitudinal + Lateral/steer categories) for
both datasets. Don't spend time trying to get `--use_lane` working on PAI-AV or
TruckDrive — there's no map data backing it to enable.
