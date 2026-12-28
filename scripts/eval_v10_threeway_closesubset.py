#!/usr/bin/env python3
"""Run the Table III comparison on the close-interaction benchmark.

The soft-min, closing-corrected, and Diff-AP configurations share the scene
order and per-scene SDEdit seed. The entry point saves risk and proximity
summaries and the ego trajectories used by the JSD postprocessing script.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# It must be. import torch  Set up before you can get cublas Go for certainty. workspace( Complement use_deterministic_algorithms)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / 'models', _REPO / 'utils', _REPO / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import config as C  # noqa: E402
GNN = _REPO  #  Compatible with original scripts GNN  References
import eval_v9_svo as E  # noqa: E402
from danger_score import close_contact_proxy_threshold  # noqa: E402
import realism_jsd as J  # noqa: E402

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DP = C.DANGER_PAIR_DIR            # danger pair  scene (see docs/DATA.md)
PD = C.PROCESSED_FEATURES_DIR     #  Preprocessing feature
CKPT = C.MAIN_CHECKPOINT          #  Main model weights (see downloading mode) README)

V_MAX, A_MAX = 0.9, 0.06

#  Seed false signal determination: Start space between two vehicles(present_gap)< SEED_NEAR_M  Consider「 Seeds approaching」,
#  Its collisions/ Proximity is not generated but is the result of initial conditions;genuine collision ”Whish” present_gap>=SEED_NEAR_M(The beginning is clearly separated.)
# And a little more. tmin>=SEED_MIN_FRAME(The center is stifling, the non-first frame is recently dispersed.).
SEED_NEAR_M = 5.0
SEED_MIN_FRAME = 5

# gen-gen min_dist  Subband (as small as dangerous))
GG_BANDS = [2.0, 3.0, 5.0, 8.0]

COMMON = dict(
    k=50, svo_target_deg=-45.0, use_relative_target=True,
    use_lowpass=True, lowpass_cutoff_ratio=0.3,
)


def make_configs():
    """Table III  Three. guidance  Configure."""
    svo_no_avoid = E.SvoTorchConfig(svo_social_force_delta_y=0.0)
    base2 = dict(
        svo_weight=0.2, lane_weight=1.0, lambda_kinematic=0.0,
        lane_constrain_agent=True, kin_constrain_agent=False,
        disable_safety_clamp=True, kinematic_projection=True,
        svo_config=svo_no_avoid, relative_delta_deg=15.0,
    )
    roles = dict(ego_relative_delta_deg=25.0, agent_relative_delta_deg=5.0)
    dbase = dict(
        base2, proximity_objective='danger_score', near_miss_target=3.0,
        proximity_tau=1.0, proximity_weight=5.0,
    )
    return [
        ('S_softmin_ref', dict(
            base2, svo_guidance_scale=3.0, proximity_weight=5.0,
            proximity_objective='softmin', collision_mode=True, collision_target=0.0,
            proximity_tau=1.0, time_varying_scale=True,
        )),
        ('C_closing_roles', dict(
            base2, **roles, svo_guidance_scale=3.0, proximity_weight=5.0,
            proximity_objective='closing', collision_mode=True, collision_target=0.0,
            proximity_tau=1.0, closing_horizon=20.0, closing_margin=0.1, closing_weight=30.0,
            time_varying_scale=True,
        )),
        ('D_danger_s1_cap1_notvs', dict(
            dbase, svo_guidance_scale=1.0, magnitude_cap=1.0,
            time_varying_scale=False, danger_score_weight=5.0,
        )),
    ]


# ──  Geometry /  Kinematic tools ────────────────────────────────────────────────────────

def min_dist_over_time(a, b):
    return float(np.linalg.norm(a - b, axis=-1).min())


def argmin_time(a, b):
    return int(np.linalg.norm(a - b, axis=-1).argmin())


def recon_pos(dxdy, last_xy):
    return last_xy[None, :] + np.cumsum(dxdy, axis=0)


def accel_stats(dxdy):
    sp = np.linalg.norm(dxdy, axis=-1)
    acc = np.abs(np.diff(sp))
    return float(sp.max()), float(acc.max()), float((acc > A_MAX).mean())


# ──  Determination Settings (Deductions) GPU Inevitability deviation; no error) ────────────────────────────

def set_determinism(enable: bool):
    torch.backends.cudnn.benchmark = False
    if not enable:
        return False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        print('[det] use_deterministic_algorithms(True, warn_only=True), cudnn.deterministic, '
              f'CUBLAS_WORKSPACE_CONFIG={os.environ.get("CUBLAS_WORKSPACE_CONFIG")}')
        return True
    except Exception as e:  # noqa: BLE001
        print(f'[det] only cudnn.deterministic is available: {e}')
        return False


# ── close-subset  Select ───────────────────────────────────────────────────────

def select_close_subset(ds, gt_thresh: float, n_close: int):
    """ Through the data set loaded, take GT min_dist<gt_thresh  Before n_close  Global index of samples."""
    idxs, gtmins = [], []
    for i in range(len(ds)):
        d = ds[i]
        e = d['ego_future_gt'].numpy()[:, :2]
        a = d['agent_future_gt'].numpy()[:, :2]
        gm = min_dist_over_time(e, a)
        if gm < gt_thresh:
            idxs.append(i)
            gtmins.append(gm)
            if len(idxs) >= n_close:
                break
    return idxs, gtmins


# ──  Projected input per sample(condition  Just once, cross. config Reuse) ────────────────

def precompute_samples(ds, idxs, gnn, cond_enc, lane_enc, chunk: int):
    """ By selected index segment build_condition, Put the amount of space required for each sample to be deduced.+numpy GT  Save As list( Cross config Reuse, ensure same input)."""
    sub = Subset(ds, idxs)
    dl = DataLoader(sub, batch_size=chunk, shuffle=False, collate_fn=E.collate_fn)
    samples = []
    for batch in dl:
        cond = E.build_condition(batch, gnn, cond_enc, DEVICE,
                                 use_agent_xy=False, lane_encoder=lane_enc)
        B = cond.shape[0]
        x0 = batch['joint_increments'].to(DEVICE)
        ego_hist_t = batch['ego_history'].to(DEVICE)
        agent_hist_t = batch['agent_history'].to(DEVICE)
        lane_t = batch['lane_polylines'].to(DEVICE)
        ego_hist_np = batch['ego_history'].numpy()
        agent_hist_np = batch['agent_history'].numpy()
        ego_fut_gt = batch['ego_future_gt'].numpy()
        agent_fut_gt = batch['agent_future_gt'].numpy()
        lane_np = batch['lane_polylines'].numpy()
        for i in range(B):
            e = ego_fut_gt[i, :, :2]
            a = agent_fut_gt[i, :, :2]
            present_gap = float(np.linalg.norm(
                ego_hist_np[i, -1, :2] - agent_hist_np[i, -1, :2]))
            samples.append(dict(
                cond=cond[i:i + 1], x0=x0[i:i + 1],
                ego_hist_t=ego_hist_t[i:i + 1], agent_hist_t=agent_hist_t[i:i + 1],
                lane_t=lane_t[i:i + 1],
                ego_hist_np=ego_hist_np[i], agent_hist_np=agent_hist_np[i],
                ego_fut_gt=ego_fut_gt[i], agent_fut_gt=agent_fut_gt[i], lane_np=lane_np[i],
                gt_min=min_dist_over_time(e, a), present_gap=present_gap,
            ))
    return samples


def recorded_ego_increments(sample):
    """ Real ego  Future Frame-to-Stand (60, 2), First frame versus last historical position."""
    return np.diff(np.vstack([sample['ego_hist_np'][-1:, :2], sample['ego_fut_gt'][:, :2]]), axis=0)


# ──  Single config  Evaluation ──────────────────────────────────────────────────────────

def run_config(name, extra, samples, danger_cfg, seed_base, ego_out=None):
    """ Generate and evaluate by scene; inflow list ego_out ..the time it is generated. ego  Add to the place."""
    per = []  #  Every sample dict
    for gidx, s in enumerate(samples):
        torch.manual_seed(seed_base + gidx)  # per-sample  Hold the noise. config  Share → apples-to-apples
        gen = diff_generate(s, extra)
        ego_dxdy = gen[:120].reshape(60, 2)
        agent_dxdy = gen[120:].reshape(60, 2)
        if ego_out is not None:
            ego_out.append(ego_dxdy)
        ego_pos = recon_pos(ego_dxdy, s['ego_hist_np'][-1, :2])
        agent_pos = recon_pos(agent_dxdy, s['agent_hist_np'][-1, :2])
        gg = min_dist_over_time(ego_pos, agent_pos)
        tmin = argmin_time(ego_pos, agent_pos)
        sp_mx, ac_mx, ac_ex = accel_stats(ego_dxdy)
        m = E.eval_single(s['ego_hist_np'], s['agent_hist_np'], ego_dxdy,
                          s['agent_fut_gt'], danger_cfg, lane_segs=s['lane_np'],
                          gen_agent_dxdy=agent_dxdy)
        per.append(dict(
            gg=gg, tmin=tmin, danger=float(m['outcome_danger']),
            coll=bool(m['has_collision']),
            offr=float(m.get('offroad_frac_road', np.nan)),
            ag_offr=float(m.get('agent_offroad_frac_road', np.nan)),
            sp_mx=sp_mx, ac_mx=ac_mx, ac_ex=ac_ex,
            present_gap=s['present_gap'], gt_min=s['gt_min'],
        ))
    return per


_DIFF = {}  # Reuse Loaded Model


def diff_generate(s, extra):
    diff = _DIFF['model']
    gen = diff.sdedit_with_full_guidance_phase2(
        s['x0'], s['cond'],
        ego_history=s['ego_hist_t'], agent_history=s['agent_hist_t'],
        lane_polylines=s['lane_t'], debug=False,
        **COMMON, **extra,
    )
    return gen.detach().cpu().numpy()[0]


# ──  Summary ────────────────────────────────────────────────────────────────────

def rate_with_wilson(events, denominator):
    if denominator == 0:
        return dict(numerator=events, denominator=denominator, rate=None, wilson95=None)
    rate = events / denominator
    z = 1.959963984540054
    scale = 1 + z**2 / denominator
    centre = (rate + z**2 / (2 * denominator)) / scale
    half_width = z * math.sqrt((rate * (1 - rate) + z**2 / (4 * denominator)) / denominator) / scale
    return dict(numerator=events, denominator=denominator, rate=rate,
                wilson95=[max(0.0, centre - half_width), min(1.0, centre + half_width)])


def summarize(name, per):
    n = len(per)
    gg = np.array([p['gg'] for p in per])
    dang = np.array([p['danger'] for p in per])
    coll = np.array([p['coll'] for p in per], dtype=bool)
    pg = np.array([p['present_gap'] for p in per])
    tmin = np.array([p['tmin'] for p in per])
    offr = np.array([p['offr'] for p in per])
    ag_offr = np.array([p['ag_offr'] for p in per])
    ac_mx = np.array([p['ac_mx'] for p in per])
    ac_ex = np.array([p['ac_ex'] for p in per])
    sp_mx = np.array([p['sp_mx'] for p in per])

    seed_near = pg < SEED_NEAR_M               #  Seeds approaching
    seed_far = ~seed_near                       # Initial separation passes the historical filter
    genuine = coll & seed_far & (tmin >= SEED_MIN_FRAME)
    threshold = close_contact_proxy_threshold(E.DangerScoreConfig())
    gt_min = np.array([p['gt_min'] for p in per])
    recorded_safe = np.isfinite(gt_min) & (gt_min >= threshold)
    close_contact_proxy = dict(
        threshold_m=threshold,
        absolute=rate_with_wilson(int(coll.sum()), n),
        filtered=rate_with_wilson(int(genuine.sum()), n),
        safe_to_contact=rate_with_wilson(int((coll & recorded_safe).sum()), int(recorded_safe.sum())),
    )

    def frac(mask, sub):
        return float(sub[mask].mean()) if mask.sum() else float('nan')

    gg_bands = {f'<{b}m': float((gg < b).mean()) for b in GG_BANDS}
    return dict(
        name=name, n=n,
        danger_mean=float(dang.mean()), danger_std=float(dang.std()),
        danger_median=float(np.median(dang)),
        gg_mean=float(gg.mean()), gg_std=float(gg.std()), gg_median=float(np.median(gg)),
        gg_bands=gg_bands,
        close_contact_proxy=close_contact_proxy,
        coll_all=float(coll.mean()),
        coll_genuine=float(genuine.mean()),          # Historical name for the filtered proxy rate
        coll_among_seedfar=frac(seed_far, coll),     #  Collision rate in initial separation samples
        coll_among_seednear=frac(seed_near, coll),   #  Collision rate in the near sample of the seed
        n_seednear=int(seed_near.sum()), n_seedfar=int(seed_far.sum()),
        present_gap_mean=float(pg.mean()),
        offr_mean=float(np.nanmean(offr)), ag_offr_mean=float(np.nanmean(ag_offr)),
        sp_mx_mean=float(sp_mx.mean()), ac_mx_mean=float(ac_mx.mean()),
        ac_ex_mean=float(ac_ex.mean()),
    )


def print_report(gt_min, summaries, seconds):
    print(f'\n{"="*118}')
    print(f'=== {summaries[0]["n"]} close-interaction scenes  '
          f'mean recorded minimum gap {np.mean(gt_min):.2f} m  time {seconds/60:.1f} min ===')
    print(f'    DANGER: danger score of the generated future.  coll_gen: collisions with an initial gap '
          f'>= {SEED_NEAR_M} m and the minimum gap at frame index >= {SEED_MIN_FRAME}')
    print('='*118)
    hdr = (f'{"config":>22}  {"DANGER":>13}  {"gg_min":>13}  {"coll_all":>8}  '
           f'{"coll_gen":>8}  {"cGseedF":>8}  {"ego_off":>7}  {"agt_off":>7}  {"accMx":>6}')
    print(hdr)
    for s in summaries:
        print(f'{s["name"]:>22}  '
              f'{s["danger_mean"]:>6.2f}±{s["danger_std"]:<5.2f}  '
              f'{s["gg_mean"]:>6.2f}±{s["gg_std"]:<5.2f}  '
              f'{s["coll_all"]*100:>7.0f}%  {s["coll_genuine"]*100:>7.0f}%  '
              f'{s["coll_among_seedfar"]*100:>7.0f}%  '
              f'{s["offr_mean"]*100:>6.0f}%  {s["ag_offr_mean"]*100:>6.0f}%  {s["ac_mx_mean"]:>6.3f}')
    print('\nClose-contact proxy: absolute | filtered | safe-to-contact (events / eligible pairs)')
    for s in summaries:
        entries = s['close_contact_proxy']
        counts = [f"{entries[key]['numerator']}/{entries[key]['denominator']}"
                  for key in ('absolute', 'filtered', 'safe_to_contact')]
        print(f"  {s['name']}: " + ' | '.join(counts))
    print(f'\n  Initial gap: {summaries[0]["n_seednear"]} scenes below {SEED_NEAR_M} m, '
          f'{summaries[0]["n_seedfar"]} at or above')
    print('\n  Share of scenes by generated minimum gap (cumulative):')
    band_hdr = '  '.join(f'<{b}m'.rjust(7) for b in GG_BANDS)
    print(f'    {"config":>22}  {band_hdr}  {"median":>7}')
    for s in summaries:
        cells = '  '.join(f'{s["gg_bands"][f"<{b}m"]*100:6.0f}%' for b in GG_BANDS)
        print(f'    {s["name"]:>22}  {cells}  {s["gg_median"]:>6.2f}m')
    print('\n  Danger median: ', '  '.join(
        f'{s["name"]}=median {s["danger_median"]:.2f}' for s in summaries))
    print('\n  Kinematics: ', '  '.join(
        f'{s["name"]}=spdMx {s["sp_mx_mean"]:.2f}/acc>a {s["ac_ex_mean"]*100:.0f}%' for s in summaries))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_close', type=int, default=150, help='number of close-interaction scenes')
    ap.add_argument('--gt_thresh', type=float, default=8.0, help='recorded minimum gap below which a scene is selected, in metres')
    ap.add_argument('--max_load', type=int, default=1000, help='maximum number of pair files to scan')
    ap.add_argument('--chunk', type=int, default=1, help='batch size of the scene encoder')
    ap.add_argument('--seed_base', type=int, default=1000)
    ap.add_argument('--deterministic', type=int, default=1)
    ap.add_argument('--output_dir', default=str(Path(C.EVAL_RESULTS_DIR) / 'v10_threeway_closesubset'))
    args = ap.parse_args()

    print(f'[eval] checkpoint = {CKPT}')
    print(f'[eval] close-subset three-way  n_close={args.n_close}  gt_thresh<{args.gt_thresh}m  '
          f'max_load={args.max_load}  seed_base={args.seed_base}')
    det_on = set_determinism(bool(args.deterministic))

    print('[1] Loading scenes ...')
    ds = E.SimpleEvalDataset(PD, DP, max_samples=args.max_load,
                             exclude_truncated=True, fix_agent_alignment=True)
    idxs, gt_min = select_close_subset(ds, args.gt_thresh, args.n_close)
    if not idxs:
        ap.error(f'No eligible scenes. Check pair and feature paths: {DP}, {PD}')
    print(f'[1] {len(idxs)} scenes with a recorded minimum gap below {args.gt_thresh} m:  '
          f'mean={np.mean(gt_min):.2f}  min={np.min(gt_min):.2f}  max={np.max(gt_min):.2f}')
    if len(idxs) < args.n_close:
        print(f'[warn] found {len(idxs)} of {args.n_close} scenes; raise --max_load (now {args.max_load})')

    print('[2] Loading the model and encoding the scenes ...')
    gnn, cond_enc, diff, _head, lane_enc = E.load_models(CKPT, DEVICE, use_agent_xy=False)
    _DIFF['model'] = diff
    danger_cfg = E.DangerScoreConfig()
    samples = precompute_samples(ds, idxs, gnn, cond_enc, lane_enc, args.chunk)
    print(f'[2] {len(samples)} scenes encoded')

    print('[3] Sampling the three configurations ...')
    t0 = time.time()
    summaries, persample, ego_out = [], {}, {name: [] for name, _ in make_configs()}
    for name, extra in make_configs():
        tc = time.time()
        per = run_config(name, extra, samples, danger_cfg, args.seed_base, ego_out[name])
        s = summarize(name, per)
        summaries.append(s)
        persample[name] = per
        print(f'  [{name}] done  DANGER={s["danger_mean"]:.2f}±{s["danger_std"]:.2f}  '
              f'gg={s["gg_mean"]:.2f}  coll_all={s["coll_all"]*100:.0f}%  '
              f'coll_gen={s["coll_genuine"]*100:.0f}%  ({time.time()-tc:.0f}s)')
    seconds = time.time() - t0

    print_report(gt_min, summaries, seconds)
    recorded = np.stack([recorded_ego_increments(s) for s in samples])
    classes = np.array([J.classify(s['ego_fut_gt'], s['agent_fut_gt']) for s in samples])
    ego_out = {name: np.stack(x) for name, x in ego_out.items()}
    print('\nEgo-motion JSD against the recorded data')
    J.print_jsd(J.ego_jsd(ego_out, recorded, classes))

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(
        meta=dict(n_close=len(samples), gt_thresh=args.gt_thresh, seed_base=args.seed_base,
                  deterministic=det_on, checkpoint=CKPT, k=COMMON['k'],
                  device=str(DEVICE), chunk=args.chunk, threads=torch.get_num_threads(),
                  seed_near_m=SEED_NEAR_M, seed_min_frame=SEED_MIN_FRAME,
                  gt_min_mean=float(np.mean(gt_min)), seconds=seconds),
        summaries=summaries,
        persample={name: [{k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                           for k, v in p.items()} for p in per]
                   for name, per in persample.items()},
    )
    np.savez_compressed(out / 'ego_trajectories.npz', gt=recorded, classes=classes, **ego_out)
    jp = out / 'eval_v10_threeway_closesubset.json'
    with open(jp, 'w') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f'\n[saved] {jp}')


if __name__ == '__main__':
    main()
