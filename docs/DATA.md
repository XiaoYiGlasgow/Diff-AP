# Building the dataset

Diff-SVO trains on ego–key-agent pairs extracted from nuPlan. We do not redistribute
nuPlan or anything derived from it, so the dataset has to be rebuilt locally. This
document records every stage and its filtering criteria so the counts can be checked.

Obtain nuPlan v1.1 from [nuplan.org](https://www.nuscenes.org/nuplan) under its own
licence, then set:

```bash
export NUPLAN_DATA_ROOT=/path/to/nuplan-v1.1/splits/train_pittsburgh
export NUPLAN_MAP_ROOT=/path/to/nuplan/dataset/maps
export NUPLAN_SENSOR_ROOT=/path/to/nuplan-v1.1/sensor_blobs   # optional
```

## The pipeline is a danger-density amplification funnel

Safety-critical interactions are rare in naturalistic driving, so the pipeline is a
cascade of selective filters rather than a format conversion. Counts below are from
the full Pittsburgh run used in the paper.

| Stage | Output | Count | Of previous | Of raw |
|---|---|---|---|---|
| 0. Raw scenario universe | nuPlan windows, 4 scenario types, Pittsburgh | ~1,885,000 | — | 100% |
| 1. Random sampling + preprocessing | unique 12-D feature files | 94,050 | 5.0% | 5.0% |
| 2. Danger-pair extraction | unique danger pairs, (60, 5) | 19,839 | 21.1% | 1.05% |
| 3. Loader-level filtering | training samples | 13,840 | 69.8% | 0.73% |

The raw universe comes from 1,560 `.db` logs. nuPlan cuts one window per labelled
timestamp (roughly one per second), so adjacent windows overlap by about 90%;
sampling randomly covers manoeuvre diversity instead of counting the same manoeuvre
many times.

## Stage 1 — scenarios to 12-D polyline features

```bash
python preprocessing/process_nuplan_to_12d.py
```

Encodes ego history, up to `NUM_AGENTS=20` surrounding agents and `LANE_NUM=40` lane
polylines of `LANE_POINTS_NUM=50` points each, within `QUERY_RADIUS=50` m. The temporal
contract is 2 s of history and 6 s of future at 10 Hz (20 past, 60 future frames). All
of these come from `config.py`, which is the single source of truth shared by
preprocessing and the model.

## Stage 2 — danger-pair extraction

```bash
python preprocessing/build_danger_pairs.py
```

Screens each scenario with TTC and proximity, selects one key agent, and keeps only
pairs where the recorded future still carries residual danger. Breakdown over the
94,050 inputs:

| Filter | Kept / dropped | Count | Of 94,050 |
|---|---|---|---|
| No eligible risky agent (no risky agent, ego static, all agents static) | dropped | 27,517 | 29.3% |
| Key risky agent selected | kept | 66,533 | 70.7% |
| └ `gt_future_danger < 0.5` — ego already avoids the conflict in the recorded future | dropped | 44,927 | 47.8% |
| └ `gt_future_danger >= 0.5` — genuine residual danger | kept | 21,606 | 23.0% |
| └ 60-frame horizon present and agent futures valid | kept | 20,316 | 21.6% |
| └ Deduplicated across scenario-type labels | **final** | **19,839** | **21.1%** |

About 21% of randomly sampled scenarios contain a genuine danger interaction: 70.7%
have a risky agent, but only about a third of those are cases the ego has not already
resolved. The funnel concentrates that 21% into a training set in which essentially
every sample is a danger interaction.

## Stage 3 — loader-level filtering

Three further filters run at load time and are not written to disk:

| Split | Input | Valid | Off-road key agent | Oncoming key agent | Missing features |
|---|---|---|---|---|---|
| speed | 7,316 | 4,850 (66.3%) | 1,484 (20.3%) | 982 (13.4%) | 0 |
| intersection | 12,523 | 8,990 (71.8%) | 2,918 (23.3%) | 615 (4.9%) | 0 |
| **total** | **19,839** | **13,840 (69.8%)** | 4,402 (22.2%) | 1,597 (8.0%) | 0 |

Off-road key agent: the ego is on-road but the key agent's recorded future leaves the
drivable area. Oncoming: the key agent's last history heading is more than 150° from
the ego's and it lies ahead, which is more common on the speed split.

## Directory layout the loader expects

The loader reads a **single flat directory** of files named `features_{token}.pkl`,
while preprocessing writes `{token}.pkl` into one subdirectory per scenario type.
Bridge the two with a symlink index directory rather than by editing the loader:

```bash
mkdir -p "$DIFFSVO_DATA_DIR/processed_features_speed_full"
cd "$DIFFSVO_DATA_DIR/processed_features_speed_full"
for f in ../processed_speed/*.pkl; do
    ln -sf "$f" "features_$(basename "$f")"
done
```

Point `--processed_data_dir` at that index directory and `--danger_pair_dir` at the
danger-pair output. The paper's main experiments use the speed split.
