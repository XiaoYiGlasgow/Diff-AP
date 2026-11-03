# Reproducing the results

Every command assumes the environment variables from [DATA.md](DATA.md) are set and
that `python tests/import_smoke.py` reports `22/22 modules imported`.

## Training

```bash
python train_diffusion_v9.py \
    --variant noxy --dataset_type speed \
    --danger_pair_dir   "$DIFFSVO_DATA_DIR/danger_pairs_speed_full" \
    --processed_data_dir "$DIFFSVO_DATA_DIR/processed_features_speed_full" \
    --epochs 50 --batch_size 4 --lr 1e-4 --save_every 10 --val_ratio 0.1
```

`--variant noxy` is the configuration reported in the paper: agent alignment fixed,
truncated agents excluded, and absolute agent coordinates withheld from the condition.
Training takes about 19 hours on three NVIDIA RTX A6000 cards. Checkpoints land in
`$DIFFSVO_CKPT_DIR`; point `config.MAIN_CHECKPOINT` at the `best_model.pt` you want to
evaluate, or set `DIFFSVO_CKPT_DIR` accordingly.

## Evaluation protocol

All evaluation scripts share one protocol, and departing from it changes the numbers:

- **Close subset.** 150 scenarios whose recorded minimum ego–agent distance is below
  8 m, taken in dataset order. Scenarios where the two vehicles never come close carry
  no interaction to shape.
- **Shared per-scenario seed.** The SDEdit noise seed is `seed_base + scenario_index`
  and is shared across every arm being compared, so arms differ only in the quantity
  under study.
- **`chunk=1`, batch size 1.** Guided diffusion amplifies floating-point differences,
  so larger chunks are not comparable with these numbers.
- **One process per comparison.** Paired arms must be generated in the same process;
  across processes, CUDA non-determinism alone moves individual scenarios by metres.

## Main comparison

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_v10_threeway_closesubset.py
```

Generates three arms and reports danger score, genuine collision rate with Wilson
intervals, off-road rate, and the maximum acceleration left after projection:

| Arm | Guidance objective |
|---|---|
| `S_softmin_ref` | soft-min distance pull towards contact |
| `C_closing_roles` | soft-min pull plus a closing-speed term, with role asymmetry |
| `D_danger_s1_cap1_notvs` | differentiable danger score `l_all`, constant step schedule — the method reported in the paper |

The genuine-collision column separates collisions produced by generation from
collisions implied by the initial conditions: a collision counts as genuine only if the
two vehicles start at least 5 m apart and reach their closest point after frame 5.

## Guidance-component ablation

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/eval_v10_ablation.py
```

Each variant is the main configuration with a single flag changed. Results are written
incrementally to `$DIFFSVO_RESULTS_DIR/v10_ablation_closesubset_chunk1/parts/`, so an
interrupted run resumes without recomputing finished arms.

| Variant | Flag change | What the guidance becomes |
|---|---|---|
| `A0_full` | — | main configuration, re-run as a sanity anchor |
| `A1_wo_danger` | `proximity_objective='softmin'` | drops the `-w_d * l_all` term; keeps the `ReLU(softmin_t d(t) - r_reach)` pull with `r_reach = 3` m, so the pair is still drawn together but near-field danger is no longer maximised |
| `A2_wo_unclamp` | `disable_safety_clamp=False` | replaces the capped raw-gradient step `s * g * min(1, c_cap/||g||)` with the earlier operator: normalise to `g/||g||`, scale by `s`, then clip the result to `grad_clip_norm`. With `s = c_cap = grad_clip_norm = 1` the two coincide whenever `||g|| >= 1` and differ only for smaller gradients |
| `A8_tvs` | `time_varying_scale=True` | replaces the constant step `s_eff(t) = s` with the decaying ramp `s_eff(t) = s (t+1)/k`, which falls from `s` to `s/k` over the reverse process |
| `A3_wo_proj` | `kinematic_projection=False` | no kinematic constraint at all |
| `A4_soft_kin` | `kinematic_projection=False`, `lambda_kinematic=0.3` | soft kinematic penalty instead of hard projection |
| `A5_wo_svo` | `svo_weight=0` | no SVO regulariser |
| `A6_wo_lane` | `lane_weight=0` | no lane regulariser |
| `A7_social_force` | default `SvoTorchConfig()` | enables the SVO social-force channel, `delta_0 = 0.2` |

Four sensitivity arms (`B1`–`B4`) sweep `danger_score_weight` over {2, 10} and
`magnitude_cap` over {0.5, 2.0}. They are not component ablations and are reported
separately in the paper.

## SVO controllability

Sweeps the commanded SVO angle and measures the realised interaction style.

```bash
# Three seed bases, 150 scenarios each, commanded angles 0 / -7.5 / -15 / -22.5 / -30 degrees
for SEED in 1000 2000 3000; do
    CUDA_VISIBLE_DEVICES=0 python scripts/diag_svo_guidance.py \
        --phase main --seed-base "$SEED" --n 150 --step 0.5 \
        --targets "-30,-22.5,-15,-7.5,0"
done

python scripts/make_table_target_alpha.py    # table
python scripts/plot_svo_controllability.py   # figure
python scripts/export_svo_full_data.py       # per-scenario CSV/JSON
```

Each run also emits a reference arm with the style step switched off, which is the
baseline the commanded arms are compared against. Set `DIFFSVO_SVO_RUNS` if the runs
live outside `$DIFFSVO_RESULTS_DIR/v10_svo_guidance_fix_20260916`, and
`DIFFSVO_SVO_OUT` to redirect the table and figure.

Two properties of the controller are worth knowing before interpreting a sweep. The
SVO loss is a smooth-L1 on the terminal angle, so for errors beyond 1 degree its
gradient depends only on the sign of the error, and the gradient is then normalised to
a unit direction per sample; the commanded target therefore enters through its sign and
not its magnitude. Consequently the response is graded only where the commanded angle
falls inside the model's natural angle distribution for that scenario, and saturates
outside it.

## Baselines

```bash
python baselines/run_baseline_eval.py                       # gradient ascent, random perturbation
python baselines/classifier_guidance/run_cg_eval.py         # classifier guidance
python baselines/safe_sim/inference.py --ckpt_dir ...       # SafeSim, see baselines/safe_sim/README.md
```

SafeSim requires its own published checkpoint, which this repository does not include.
