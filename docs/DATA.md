# Building the dataset

Diff-AP trains on ego–key-agent pairs extracted from nuPlan. The 367 benchmark scenes
come ready to use with the artifacts archive (see the [README](../README.md)). This
document describes how to extract new pairs from nuPlan and records every stage, its
filtering criteria and its counts.

Obtain nuPlan v1.1 from [nuplan.org](https://www.nuscenes.org/nuplan) under its own
licence, then set:

```bash
export NUPLAN_DATA_ROOT=/path/to/nuplan-v1.1/splits/train_pittsburgh
export NUPLAN_MAP_ROOT=/path/to/nuplan/dataset/maps
export NUPLAN_SENSOR_ROOT=/path/to/nuplan-v1.1/sensor_blobs   # optional
```

## Filtering stages

Close interactions are rare in recorded driving. Stage 2 keeps scenes in which the ego
vehicle and one other vehicle come into conflict, and stage 3 checks the road position and
heading of that key agent. The counts come from the Pittsburgh split used in the paper.

| Stage | Output | Count | Of previous | Of all windows |
|---|---|---|---|---|
| 0. nuPlan windows | windows of 4 scenario types, 1,560 logs | ~1,885,000 | — | 100% |
| 1. Random sampling | 12-D feature files | 94,050 | 5.0% | 5.0% |
| 2. Danger-pair extraction | ego–key pairs | 19,839 | 21.1% | 1.05% |
| 3. Loading checks | valid pairs | 13,840 | 69.8% | 0.73% |

nuPlan cuts about one window per second, and adjacent windows overlap by about 90%. Random
sampling spreads the selection over different manoeuvres.

The released checkpoint uses the pairs from the speed scenario types: 7,316 of the 19,839
extracted pairs, 4,850 after the loading checks, and 3,178 after removing pairs whose key
agent is not recorded for the full 6 s.

## Build fresh inputs

Generate candidate pairs first, then build the feature file for each selected scenario.
Use an empty output directory for a new dataset. This small run requests 1,000 scenarios
and finishes in about 15 minutes:

```bash
export DIFFSVO_DATA_DIR="$PWD/data_new"
python preprocessing/build_danger_pairs.py --n_scenarios 1000 --seed 42 --output "$DIFFSVO_DATA_DIR/danger_pairs_speed_full"
python preprocessing/process_nuplan_to_12d.py --batch "$DIFFSVO_DATA_DIR/processed_features_speed_full" --pair-dir "$DIFFSVO_DATA_DIR/danger_pairs_speed_full"
```

`--all` processes the available split, and `--scenario_types` restricts the nuPlan
scenario types. The batch feature command uses the saved pair tokens, so both
outputs share the same scenario keys. Without `--pair-dir`, feature extraction
uses its standalone, at-most-10,000-scenario path.

New pair files use schema version 2. The ego and key histories end at the
recorded anchor. Both futures contain 60 recorded `[x, y, heading, vx, vy]`
states in the anchor ego frame, with positions in metres, heading in radians,
and velocities in metres per second. The loader derives the first displacement
from the anchor and subsequent displacements from consecutive future positions.
The new extractor requires the key vehicle to be tracked at each future sample
and skips incomplete key futures.

## Released checkpoint and benchmark scenes

The released checkpoint was trained on these 3,178 pairs, 2,860 for training and 318 for
validation, and selected at epoch 48. The 150- and 330-scene benchmarks are drawn from
the same pool. `benchmarks/table_iii_scenes.json` and `benchmarks/table_v_scenes.json` list
their nuPlan scenario tokens and key-agent indices.

The benchmark pair files predate schema version 2 and carry no schema marker. The loader
detects this and applies their alignment and truncation rules automatically. Keep newly
extracted pairs in a separate `DIFFSVO_DATA_DIR`, because the two formats align histories
differently.

For a held-out experiment, reserve distinct driving logs before feature extraction and
give them their own data directory.
