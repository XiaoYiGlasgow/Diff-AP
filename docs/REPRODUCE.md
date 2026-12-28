# Reproducing the Diff-AP experiments

Install the environment and unpack the artifacts archive as described in the
[README](../README.md), then run the commands below from the repository root.

| Result | Script | Reported run | Generated scenes |
| --- | --- | --- | --- |
| Table III | `eval_v10_threeway_closesubset.py` | CPU, 6 threads | 3 arms × 150 |
| Table IV | `diag_svo_guidance.py`, `make_table_target_alpha.py` | GPU | 3 seeds × 6 arms × 150 |
| Tables V and VI | `eval_v10_stratified.py`, `realism_jsd.py` | GPU | 330 |
| Table VII | `eval_v10_ablation.py` | GPU | 13 arms × 150 |

One scene of the Diff-AP configuration takes about 4 s on six CPU threads and 7 s on an idle
NVIDIA RTX A6000, because the sampler runs scene by scene. Table III takes about 14 minutes
on CPU. The 330 scenes of Table V take about 21 minutes of CPU sampling, or 8 minutes in
three parallel shards with 4 threads each.

## Archived results

`results/` stores the per-scene outputs behind every table. These commands take seconds
and need no GPU, weights or scenes:

```bash
python scripts/print_tables.py                 # Tables III, V, VI and VII
python scripts/make_table_target_alpha.py      # Table IV
python scripts/plot_svo_controllability.py     # figure for the Table IV sweep
python scripts/export_svo_full_data.py         # per-scenario Table IV data
```

`python scripts/print_tables.py --own` prints the same tables from your runs in
`eval_results/`.

## Evaluation protocol

The sampler edits a recorded joint ego–key future by partially noising it at diffusion
index `k=50`, conditioned on scene features and recorded-future risk. Conditioning and
sampling both use batch size 1. The noise seed of a scene is a base plus an index, shared by
all configurations. The index is the position in the 150-scene list (Tables III, IV and VII)
or `gidx` in `benchmarks/table_v_scenes.json` (Tables V and VI). The base is 1000, and
Table IV repeats the sweep with 1000, 2000 and 3000.

A collision is an ego–key centre distance below **3.125 m**, a proxy computed from the
default vehicle dimensions. Tables III and VII count collisions that develop during the
rollout: the pair starts at least 5 m apart and reaches its minimum gap 0.6 s or later into
the future. Tables IV and V count every collision, and Table V calls this share of scenes the
flip rate; 16 of its 330 recorded pairs already pass within 3.125 m. The JSON output of
Tables III and VII holds both rates (`coll_genuine` and `coll_all`), and a new run adds the
numerators, denominators and Wilson intervals under `close_contact_proxy`.

## Table III · Guidance configurations

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
python scripts/eval_v10_threeway_closesubset.py
```

The benchmark is the first 150 scenes, in sorted file order, whose recorded minimum
centre distance is below 8 m.

| Arm | Paper name | Guidance |
| --- | --- | --- |
| `S_softmin_ref` | Soft-min | soft-min distance pull, contact target, time-varying schedule |
| `C_closing_roles` | Closing-corrected | soft-min distance and closing speed, asymmetric SVO offsets |
| `D_danger_s1_cap1_notvs` | Diff-AP | differentiable danger score, reach term, constant capped step |

Expected values on CPU:

| Arm | Danger | Median | Gap < 8 m | Collision | Ego off-road | JSD speed / acceleration / heading |
| --- | --- | --- | --- | --- | --- | --- |
| Soft-min | 5.60 ± 5.87 | 1.11 | 59% | 29% | 18.6% | 0.1378 / 0.2471 / 0.3375 |
| Closing-corrected | 4.20 ± 3.52 | 3.45 | 69% | 43% | 20.8% | 0.1447 / 0.2057 / 0.2837 |
| Diff-AP | 7.38 ± 4.63 | 7.40 | 91% | 57% | 7.6% | 0.1321 / 0.0764 / 0.0770 |

## Table IV · SVO target sweep

```bash
export DIFFSVO_SVO_RUNS="$PWD/eval_results/svo_targets"
for SEED in 1000 2000 3000; do
    CUDA_VISIBLE_DEVICES=0 python scripts/diag_svo_guidance.py \
        --phase main --device cuda --seed-base "$SEED" --n 150 --step 0.5 \
        --acc-smooth 1 --targets=-30,-22.5,-15,-7.5,0 \
        --out "$DIFFSVO_SVO_RUNS/seed$SEED"
done
python scripts/make_table_target_alpha.py
```

With `DIFFSVO_SVO_RUNS` unset, the last command reads the archived sweep in
`results/table_iv/`. It writes two tables to `outputs/svo_controllability/`:

- `table_target_alpha_A_median_ci.tex` averages the three seeds within each scene. Angles and
  danger are medians over the 150 scenes, collision rate and cap frames are means, and all
  four carry scenario-bootstrap 95% intervals. The Δ columns are median paired differences
  from the Reference row with a sign-test *p* value.
- `table_target_alpha_B_mean_range.tex` gives means over the three seeds with the range
  across seeds.

Values of the first table:

| Target | Ego SVO | Key-agent SVO | Danger | Collision | Cap frames |
| --- | --- | --- | --- | --- | --- |
| Reference | −6.9° | −0.9° | 5.80 | 56.4% | 8.7% |
| 0° | 7.4° | 9.3° | 6.10 | 57.6% | 22.2% |
| −7.5° | 2.6° | 0.8° | 6.58 | 61.1% | 19.7% |
| −15° | −6.1° | −6.8° | 6.17 | 58.7% | 16.7% |
| −22.5° and −30° | −6.5° | −9.1° | 6.42 | 58.9% | 16.9% |

**Reference** is the Diff-AP configuration of Table III: the SVO term has weight 0.2 and a
relative offset of 15°. The other rows replace that term with a separate normalised gradient
step of size 0.5 towards the target angle.

**Targets −22.5° and −30° give the same trajectories.** The loss is a smooth L1 with a 1°
transition, and its gradient is normalised over the joint ego–key trajectory at every
denoising step. The update therefore depends on the sign of the angle error, which is the
same for both targets throughout sampling.

**SVO read-outs.** The paper uses three related angles:

- Equations (9)–(13) define the per-step angle used by the default guidance
  (`compute_ego_svo_torch_timevarying`). Its relative target comes from the recorded
  trajectory and stays fixed during sampling. With the paper's weight vectors it lies
  between about −5.0° and 9.7°.
- Table IV optimises the terminal soft cumulative angle and reports the terminal hard
  cumulative angle.
- Fig. 4 shows the hard cumulative angle over time, initialised from the recorded history
  and interpolated for display.

## Tables V and VI · Interaction type and initial gap

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
python scripts/eval_v10_stratified.py
```

To run three shards in parallel:

```bash
(
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  for I in 0 1 2; do python scripts/eval_v10_stratified.py --shard $I/3 & done; wait
  python scripts/eval_v10_stratified.py --merge 3
)
```

`benchmarks/table_v_scenes.json` lists the 330 scenes: 115 oncoming, 115 same-direction
and 100 with a slow key agent. Aggregates on both devices:

| Group | Δdanger, GPU (paper) | Δdanger, CPU | Flip rate, GPU (paper) | Flip rate, CPU |
| --- | --- | --- | --- | --- |
| Oncoming | 2.94 ± 0.89 | 3.13 ± 0.88 | 66% | 65% |
| Same-direction | 3.34 ± 0.68 | 3.66 ± 0.72 | 44% | 51% |
| Slow key agent | 5.75 ± 1.20 | 5.03 ± 1.16 | 63% | 61% |
| Overall | 3.93 ± 0.55 | 3.89 ± 0.54 | 58% | 59% |

Use these aggregates to check a new run. Single type-by-gap cells hold 25–40 scenes, and
their flip rates move by up to 20 percentage points between devices.

The script also prints the off-road, acceleration and JSD columns of Table VI. The archived
Table VI JSD comes from `results/table_vi_ego_trajectories.npz`:

```bash
python scripts/realism_jsd.py results/table_vi_ego_trajectories.npz
```

## Table VII · Guidance ablation

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_v10_ablation.py
```

`--arms A0_full,A5_wo_svo` runs a subset and `--n_close 10` a smaller benchmark. Finished
arms are cached under `eval_results/v10_ablation_closesubset_chunk1/parts/<run-id>/`. An
interrupted run resumes, and later subsets add to the same table, while inputs, code,
configuration and device stay the same.

Table III is a CPU run and Table VII a GPU run. The full method appears in both, with a
collision rate of 57% [49, 64] on CPU and 45% [37, 53] on GPU. Each table compares its arms
on one device with shared noise.

## Training

```bash
export DIFFSVO_DATA_DIR="$PWD/data_new"     # built with docs/DATA.md
CUDA_VISIBLE_DEVICES=0 python train_diffusion_v9.py --variant noxy --dataset_type speed \
    --danger_pair_dir "$DIFFSVO_DATA_DIR/danger_pairs_speed_full" \
    --processed_data_dir "$DIFFSVO_DATA_DIR/processed_features_speed_full" \
    --output_dir ./checkpoints/new --epochs 50 --batch_size 4 --lr 1e-4 \
    --save_every 10 --val_ratio 0.1 --seed 42 --val_seed 12345
```

The released checkpoint used these settings on 3,178 pairs (2,860 training, 318
validation). Training took 18 h 52 min on one NVIDIA RTX A6000 with about 40 GB of GPU memory,
and epoch 48 had the best validation score. To evaluate a new model, point
`DIFFSVO_CKPT_DIR` at the run directory that contains its `best_model.pt`.

SHA-256 of the released `checkpoints/best_model.pt`, stored without optimiser state:
`fc8f5d23c2945e452e3105cb4a8825f22f93552267b3b8e9ab7681484576e13f`.
