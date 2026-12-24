# Diff-AP

Reference implementation of **Diff-AP**, a diffusion-based generator for controllable
safety-critical driving scenarios that preserves behavioural and physical plausibility.
The method couples a conditional DDPM over the joint ego–key-agent future with
test-time guidance from (i) a differentiable danger objective, (ii) a Social Value
Orientation (SVO) term that sets the *interaction style* of the pair, and (iii) a hard
kinematic projection that keeps every generated trajectory feasible.

Paper: *Scenario Generation with Time-varying Behavioural Characteristics and
Interactions* — Wenjing Zhao, Xiao Yi, Dezong Zhao, Zixuan Huang, Xidong Yan,
Irfanullah Khan, David Flynn.

## Scenario demos

Three examples from the paper show the generated ego and key-agent trajectories
alongside their time-varying SVO angles. Click a preview to open the full MP4.

| Oncoming near miss | Same-direction near miss | Slow key-agent collision |
| --- | --- | --- |
| [![Oncoming near miss](docs/media/oncoming-near-miss.gif)](docs/media/oncoming-near-miss.mp4) | [![Same-direction near miss](docs/media/same-direction-near-miss.gif)](docs/media/same-direction-near-miss.mp4) | [![Slow key-agent collision](docs/media/slow-key-agent-collision.gif)](docs/media/slow-key-agent-collision.mp4) |

The demos combine Diff-AP trajectories with map and background-traffic
visualisations adapted from the [nuPlan dataset](https://www.nuscenes.org/nuplan)
(© Motional). The MP4s and GIF previews are shared under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
subject to the [nuPlan Terms of Use](https://www.nuscenes.org/terms-of-use).

## What this repository contains

Everything needed to train the model, generate scenarios, and reproduce the paper's
quantitative results. It does **not** contain model weights or data — see
[Not included](#not-included).

```
config.py                       all paths via environment variables; scenario/model contracts
train_diffusion_v9.py           training entry point
train_diffusion_gnn_trans.py    model assembly, dataset, loss (used by the entry point)

models/
  transformer_predictor.py      GNN + Transformer trajectory predictor (Sec. IV-D)
  scene_condition_encoder.py    scene-condition encoder and agent prediction head
  danger_diffusion.py           conditional DDPM, SDEdit init, guidance loop, hard projection

utils/
  danger_score.py               danger score l_all, evaluation version (Eq. 14)
  danger_score_torch.py         danger score l_all, differentiable version used by guidance
  svo_torch.py                  SVO angle alpha, differentiable
  svo_readout.py                cumulative SVO read-out used for reporting
  kinematic_v6_0.py             kinematic encode/decode and the feasibility projection (Eq. 21)
  bezier_torch_v6_0.py          optional Bezier smoothing of the guidance field
  trajectory_converter.py       conversions between model output and nuPlan trajectories
  dataset.py, gnn_module.py     graph containers and subgraph pooling
  data_utils.py                 nuPlan map/agent feature encoding
  ttc_filter.py                 TTC-based danger-pair screening and key-agent selection
  agent_labels.py, lane_labels.py

preprocessing/
  process_nuplan_to_12d.py      nuPlan scenarios -> 12-D polyline features
  build_danger_pairs.py         danger-pair extraction (TTC screening + key-agent selection)
  trajectory_utils.py

scripts/
  eval_v9_svo.py                shared evaluation infrastructure (model loading, dataset, metrics)
  eval_v10_threeway_closesubset.py  main comparison on the close subset
  eval_v10_ablation.py          guidance-component ablation
  diag_svo_guidance.py          SVO controllability experiment (sweeps the commanded angle)
  make_table_target_alpha.py    SVO controllability table
  plot_svo_controllability.py   SVO controllability figure
  export_svo_full_data.py       per-scenario SVO data export

baselines/                      gradient ascent, random perturbation, classifier guidance, SafeSim
tests/import_smoke.py           imports every module in the dependency closure
docs/DATA.md                    how to build the dataset from nuPlan
docs/REPRODUCE.md               commands for each table and figure
```

## Installation

Python 3.9, CUDA 11.8, PyTorch 2.0.1 is the tested configuration.

```bash
conda create -n diffsvo python=3.9 && conda activate diffsvo
pip install torch==2.0.1+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install torch_geometric==2.6.1
pip install -r requirements.txt

# nuPlan devkit, required for data preparation
git clone https://github.com/motional/nuplan-devkit
pip install -e ./nuplan-devkit
```

Install nuplan-devkit with `pip install -e`. Do not add a source checkout to
`PYTHONPATH`: it carries a wheel-cache directory named `torch/` at its root that
shadows the real PyTorch.

Then point the code at your nuPlan copy and check the install:

```bash
export NUPLAN_DATA_ROOT=/path/to/nuplan-v1.1/splits/train_pittsburgh
export NUPLAN_MAP_ROOT=/path/to/nuplan/dataset/maps

python tests/import_smoke.py     # expects "22/22 modules imported"
```

`config.py` resolves every path from the environment. Besides the two above, the
optional `DIFFSVO_DATA_DIR`, `DIFFSVO_CKPT_DIR`, `DIFFSVO_RESULTS_DIR` and
`DIFFSVO_OUTPUT_DIR` relocate the data, checkpoint, evaluation-result and figure
directories, which otherwise default to `data/`, `checkpoints/`, `eval_results/`
and `outputs/` inside the repository.

## Quick start

```bash
# 1. Build the dataset from nuPlan (see docs/DATA.md for the full pipeline)
python preprocessing/build_danger_pairs.py
python preprocessing/process_nuplan_to_12d.py

# 2. Train
python train_diffusion_v9.py --variant noxy --dataset_type speed \
    --danger_pair_dir  "$DIFFSVO_DATA_DIR/danger_pairs_speed_full" \
    --processed_data_dir "$DIFFSVO_DATA_DIR/processed_features_speed_full" \
    --epochs 50 --batch_size 4 --lr 1e-4

# 3. Generate and evaluate
CUDA_VISIBLE_DEVICES=0 python scripts/eval_v10_threeway_closesubset.py
```

`docs/REPRODUCE.md` gives the exact command for every table and figure in the paper.

## Not included

- **Model weights.** Not distributed. Training the main configuration takes about
  19 hours on three NVIDIA RTX A6000 cards; `docs/REPRODUCE.md` states the settings.
- **Data.** nuPlan is released under its own non-commercial licence and the repository does not
  distribute dataset files or preprocessed training data. Obtain nuPlan from
  [nuplan.org](https://www.nuscenes.org/nuplan) and run the preprocessing pipeline;
  `docs/DATA.md` documents each stage and its filtering criteria.

Experiments in the paper use the `train_pittsburgh` split of nuPlan v1.1.

## Notes on reproducibility

Guided diffusion amplifies floating-point differences: a perturbation of order
1e-6 in the condition can change a generated trajectory qualitatively. Two
consequences matter when comparing configurations.

- Paired comparisons must run **in the same process**. Across processes, CUDA
  non-determinism alone produces metre-level differences on individual scenarios.
- The canonical evaluation setting is `chunk=1` with batch size 1, with a
  per-scenario SDEdit seed shared across the configurations being compared, so that
  arms differ only in the quantity under study. The evaluation scripts in `scripts/`
  already follow this convention.

## Licence

Code: MIT, see [LICENSE](LICENSE). The nuPlan dataset is subject to its own licence,
which this repository does not alter or extend.

## Citation

A citation will be added once the paper is published.
