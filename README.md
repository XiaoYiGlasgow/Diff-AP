# Diff-AP

Reference implementation of **Diff-AP**, a diffusion-based generator for controllable
safety-critical driving scenarios that preserves behavioural and physical plausibility.
The method couples a conditional DDPM over the joint ego–key-agent future with
test-time guidance from (i) a differentiable danger objective, (ii) a Social Value
Orientation (SVO) term that sets the *interaction style* of the pair, and (iii) a hard
kinematic projection that keeps every generated trajectory feasible.

Paper: *Adversarial and Interactive Scenario Generation for Autonomous Driving in Mixed
Traffic* — Wenjing Zhao, Xiao Yi, Dezong Zhao, Zixuan Huang, Xidong Yan, Irfanullah Khan,
Guy Walker, David Flynn.

## Scenario demos

Three examples from the paper show the generated ego and key-agent trajectories
alongside their time-varying SVO angles. Click a preview to open the full MP4.

| Oncoming near miss | Same-direction near miss | Slow key-agent collision |
| --- | --- | --- |
| [![Oncoming near miss](docs/media/oncoming-near-miss.gif?v=20261227-2)](docs/media/oncoming-near-miss.mp4) | [![Same-direction near miss](docs/media/same-direction-near-miss.gif?v=20261227-2)](docs/media/same-direction-near-miss.mp4) | [![Slow key-agent collision](docs/media/slow-key-agent-collision.gif?v=20261227-2)](docs/media/slow-key-agent-collision.mp4) |

The demos combine Diff-AP trajectories with map and background-traffic
visualisations adapted from the [nuPlan dataset](https://www.nuscenes.org/nuplan)
(© Motional). The MP4s and GIF previews are shared under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
subject to the [nuPlan Terms of Use](https://www.nuscenes.org/terms-of-use).

## What this repository contains

Code, weights, benchmark scenes and archived results for Diff-AP. A CPU is enough to
regenerate Table III, and `results/` holds the per-scene outputs behind Tables III–VII.
[Reproducing the results](docs/REPRODUCE.md) gives the command, device and running time
for each table.

```
config.py                       all paths via environment variables; scenario/model contracts
train_diffusion_v9.py           training entry point
train_diffusion_gnn_trans.py    model assembly, dataset, loss (used by the entry point)

models/
  transformer_predictor.py      GNN + Transformer trajectory predictor (Sec. IV-C)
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
  eval_v10_threeway_closesubset.py  Table III, guidance configurations
  diag_svo_guidance.py          Table IV, sweep over the commanded SVO angle
  make_table_target_alpha.py    Table IV, statistics and LaTeX
  plot_svo_controllability.py   figure for the Table IV sweep
  export_svo_full_data.py       per-scenario export of the Table IV sweep
  eval_v10_stratified.py        Tables V and VI, 330 scenes by interaction type and gap
  realism_jsd.py                JSD columns of Tables III and VI
  eval_v10_ablation.py          Table VII, guidance ablation
  print_tables.py               prints Tables III, V, VI and VII from saved results

benchmarks/                     scene lists of the 150- and 330-scene benchmarks
results/                        archived per-scene results for Tables III-VII
tests/                          import, data-interface and archived-result checks
docs/DATA.md                    how to build the dataset from nuPlan
docs/REPRODUCE.md               commands for each table
```

## Installation

Tested with Python 3.9, CUDA 11.8 and PyTorch 2.0.1 on Linux.

```bash
git clone https://github.com/XiaoYiGlasgow/Diff-AP && cd Diff-AP
conda create -n diffap python=3.9 && conda activate diffap
pip install torch==2.0.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
pip install torch_geometric==2.6.1
pip install -r requirements.txt

git clone https://github.com/motional/nuplan-devkit ../nuplan-devkit
pip install -e ../nuplan-devkit
pip install -r requirements-nuplan.txt      # runtime dependencies of nuplan-devkit

python tests/import_smoke.py                # 26/26 modules imported
python -m unittest discover -s tests        # 8 tests
```

## Quick start

**1. Download the weights and benchmark scenes** (42 MB) into the repository root:

```bash
curl -LO https://github.com/XiaoYiGlasgow/Diff-AP/raw/artifacts/diffap_artifacts_v1.tar.gz
echo "f0a8b945c4985b16e24f3372644e16ac0cd77e82aff7fb5363fcc1b2a3eaddd6  diffap_artifacts_v1.tar.gz" | sha256sum -c
tar xzf diffap_artifacts_v1.tar.gz          # creates checkpoints/ and data/
```

The archive contains the Diff-AP checkpoint and the 367 scenes used in Tables III–VII,
so the evaluation runs without a nuPlan download.

**2. Run ten scenes of Table III** (about 80 seconds on CPU):

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
python scripts/eval_v10_threeway_closesubset.py --n_close 10
```

| Configuration | Danger | Mean minimum gap (m) | Collision |
| --- | --- | --- | --- |
| `S_softmin_ref` | 4.17 ± 4.04 | 9.79 | 40% |
| `C_closing_roles` | 4.27 ± 3.54 | 6.57 | 30% |
| `D_danger_s1_cap1_notvs` (Diff-AP) | 3.49 ± 3.06 | 5.21 | 30% |

**3. Regenerate the full tables.** Remove `--n_close 10` for the 150 scenes of Table III
(about 14 minutes), and follow [REPRODUCE.md](docs/REPRODUCE.md) for the other tables.
`python scripts/print_tables.py` prints the archived tables; add `--own` to print yours.

To train on your own nuPlan extraction, follow [DATA.md](docs/DATA.md) and the training
section of [REPRODUCE.md](docs/REPRODUCE.md). Training takes about 19 hours on one
NVIDIA RTX A6000 and about 40 GB of GPU memory.

`config.py` resolves every path from the environment. `DIFFSVO_DATA_DIR`,
`DIFFSVO_CKPT_DIR`, `DIFFSVO_RESULTS_DIR` and `DIFFSVO_OUTPUT_DIR` relocate the data,
checkpoint, result and figure directories, which default to `data/`, `checkpoints/`,
`eval_results/` and `outputs/` inside the repository. Dataset construction also reads
`NUPLAN_DATA_ROOT` and `NUPLAN_MAP_ROOT`.

## Reproducibility

Every scene has a fixed noise seed, shared by the configurations being compared, and is
sampled with batch size 1. CPU runs repeat bit for bit with 4 or 6 threads. Guided sampling amplifies
floating-point differences, so GPU runs vary by metres on individual scenes and the two
devices give different aggregates: the Diff-AP collision rate is 57% on CPU and 45% on GPU
for the 150-scene benchmark (collisions that develop during the rollout, as in Table III),
and 59% and 58% for the 330-scene benchmark (all collisions, as in Table V). Compare
configurations within one process and on one device.

## Licence

- **Code:** MIT, see [LICENSE](LICENSE).
- **Weights, benchmark scenes and archived results:** adapted from the
  [nuPlan dataset](https://www.nuscenes.org/nuplan) (© Motional) and shared under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) and the
  [nuPlan Terms of Use](https://www.nuscenes.org/terms-of-use).

## Citation

A citation will be added once the paper is published.
