#!/usr/bin/env python3
"""Table IV:SVO  Target scan. —— pilot( Step length)/ main(Dose- Response).

 Arm.:
  base               Reference =  Main Configuration D_danger_s1_cap1_notvs(SVO  Item weights 0.2, Relative Offset 15°)
  st{step}_tg{tgt}    Main + svo_measure='soft_cumulative', svo_loss_mode='two_sided',
                     svo_step=step, use_relative_target=False, svo_target_deg=tgt(agent  Same goal)
 Constraints:
  -  All arms run in the same process, share it once. V.select_close_subset + V.precompute_samples(chunk=1) It’s... samples;
  -  Before each sample is generated torch.manual_seed(seed_base + gidx);V.set_determinism(True);
  -  Direct Call diff.sdedit_with_full_guidance_phase2(**dict(V.COMMON, **extra))(V.diff_generate It repeats key words.).
 Reads (samples per arm): Hard and cumulative α The end frame. 0..4  Frame;ego  Initial amount from history,agent  Initial 0),
   Soft add α  Last Frame (with guidance  Same cfg),  Step out of the frame./ Number of incidents of aggressive acceleration, ego I’m not sure. 0  Frame Speed −  History End Speed,
  ego/agent  Average speed versus 6 s  Road, outcome_danger, has_collision, offroad,  Minimum centre distance, ego  Maximum Speed/ Speed, trajectory..
 Products:<out>/parts/<arm>.npz( Write on each arm and run; no re-entry if signature does not match), <out>/parts/gt.npz(GT  Same-calibre readings),
  <out>/summary.json( Average reading per arm/ Medium).

 Usage (in the warehouse root directory)):
  python scripts/diag_svo_guidance.py --phase pilot [--steps 0.5,1,2] [--targets=-30,30] [--n 30]
  python scripts/diag_svo_guidance.py --phase main --step 0.5 --targets=-30,-22.5,-15,-7.5,0 --n 150 --seed-base 1000 --out < Contents>
  CPU  Smoke.:CUDA_VISIBLE_DEVICES="" python ... --device cpu --n 2 --phase pilot --steps 1 --targets -30,30 --out < Temporary Directory>
"""
import argparse
import hashlib
import json
import logging
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

# It must be. import torch  Preset(cublas  Determination workspace;CPU Threads Default 4, Promise. CPU  Up to the top, re-emerge.)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '4')

import numpy as np  # noqa: E402
import torch  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / 'models', _REPO / 'utils', _REPO / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import config as C  # noqa: E402
GNN = _REPO  #  Compatible with original scripts GNN  References
import eval_v10_threeway_closesubset as V  # noqa: E402
import svo_readout as R  # noqa: E402
from svo_torch import (compute_svo_soft_cumulative_torch,  # noqa: E402
                                    default_svo_soft_cfg)

E = V.E
logger = logging.getLogger('diag_svo_guidance_fix')

DT = 0.1                      #  Frame Interval s
HORIZON_S = 6.0               #  Future 60  Frame = 6 s
N_T = 60
MAIN_CFG = 'D_danger_s1_cap1_notvs'
GT_THRESH = 8.0               # close-subset：GT min_dist < 8 m
SRC_FILES = ('utils/svo_torch.py', 'models/danger_diffusion.py')


# ──  Arm Definition ────────────────────────────────────────────────────────────────────

def arm_name(step: float, target: float) -> str:
    """ Arms, like st0.5_tg-30, st1_tg+30."""
    return f'st{step:g}_tg{target:+g}'


def build_arms(phase: str, steps: List[float], targets: List[float], step: float,
               soft_cfg: Dict[str, Any]) -> List[Tuple[str, dict]]:
    """base +  Each (step, target)  combinations; new arms =  Main Configuration +  Target angle guidance( Soft add SVO with guidance  Same cfg)."""
    base = dict(V.make_configs())[MAIN_CFG]
    combos = [(s, t) for s in steps for t in targets] if phase == 'pilot' else [(step, t) for t in targets]
    arms = [('base', dict(base))]
    for s, t in combos:
        arms.append((arm_name(s, t), dict(
            base, svo_measure='soft_cumulative', svo_soft_cfg=dict(soft_cfg),
            svo_loss_mode='two_sided', svo_step=float(s),
            use_relative_target=False, svo_target_deg=float(t))))
    return arms


# ──  Read ──────────────────────────────────────────────────────────────────────

def hard_cumulative(dxdy: np.ndarray, hist: np.ndarray, cfg: Dict[str, Any]) -> Dict[str, float]:
    """ Hard cum SVO(svo_readout.alpha_cumulative),And the future. 0..seam_skip  Frame Event Settings 0 Recalculate the end frame."""
    sp = np.linalg.norm(np.asarray(dxdy, np.float64), axis=-1) / DT
    r = R.alpha_cumulative(sp, hist, dth=cfg['dth'], ath=cfg['ath'], acc_smooth=cfg['acc_smooth'])
    yf, af = r['yf'].copy(), r['af'].copy()
    yf[:cfg['seam_skip'] + 1] = 0.0
    af[:cfg['seam_skip'] + 1] = 0.0
    y_end = r['Y0'] + yf.sum()
    a_end = r['A0'] + af.sum()
    x = max(1.0 - 0.10 * y_end + 0.15 * a_end, 0.1)
    y = 0.15 * y_end - 0.10 * a_end
    return dict(alpha_T=float(np.degrees(np.arctan2(y, x))), n_yield=float(yf.sum()),
                n_aggr=float(af.sum()), Y0=float(r['Y0']), A0=float(r['A0']))


def soft_alpha_T(dxdy: np.ndarray, hist: Any, cfg: Dict[str, Any]) -> float:
    """ Soft add α  End Frame(float64, CPU  Calculate, not related to equipment);hist=None  As an initial amount 0."""
    d = torch.from_numpy(np.asarray(dxdy, np.float64))
    h = None if hist is None else torch.from_numpy(np.asarray(hist))
    return float(compute_svo_soft_cumulative_torch(d, h, cfg)[-1])


def readout(ed: np.ndarray, ad: np.ndarray, s: dict, soft_cfg: Dict[str, Any], danger_cfg: Any) -> Dict[str, Any]:
    """ All readings in single samples;ed/ad Yes (60,2) ego/agent Incremental."""
    eh, ah = s['ego_hist_np'], s['agent_hist_np']
    zero_hist = np.zeros_like(eh)
    s1_cfg = dict(soft_cfg, acc_smooth=R.ACC_SMOOTH_DEFAULT)   #  Current reading caliber (unstable before count), by-reader
    s5_cfg = dict(soft_cfg, acc_smooth=5)                      #  Fixed 0.5 s  Smooth caliber, whatever. --acc-smooth  Change, cross-run.
    he, ha = hard_cumulative(ed, eh, soft_cfg), hard_cumulative(ad, zero_hist, soft_cfg)
    he1, ha1 = hard_cumulative(ed, eh, s1_cfg), hard_cumulative(ad, zero_hist, s1_cfg)
    he5, ha5 = hard_cumulative(ed, eh, s5_cfg), hard_cumulative(ad, zero_hist, s5_cfg)
    ep, ap = V.recon_pos(ed, eh[-1, :2]), V.recon_pos(ad, ah[-1, :2])
    e_len = float(np.linalg.norm(ed, axis=-1).sum())
    a_len = float(np.linalg.norm(ad, axis=-1).sum())
    sp_mx, ac_mx, ac_ex = V.accel_stats(ed)
    m = E.eval_single(eh, ah, ed, s['agent_fut_gt'], danger_cfg, lane_segs=s['lane_np'], gen_agent_dxdy=ad)
    return dict(
        alpha_hard_ego_T=he['alpha_T'], alpha_hard_agent_T=ha['alpha_T'],
        alpha_soft_ego_T=soft_alpha_T(ed, eh, soft_cfg), alpha_soft_agent_T=soft_alpha_T(ad, None, soft_cfg),
        alpha_hard_s1_ego_T=he1['alpha_T'], alpha_hard_s1_agent_T=ha1['alpha_T'],
        alpha_hard_s5_ego_T=he5['alpha_T'], alpha_hard_s5_agent_T=ha5['alpha_T'],
        ego_n_yield=he['n_yield'], ego_n_aggr=he['n_aggr'],
        agent_n_yield=ha['n_yield'], agent_n_aggr=ha['n_aggr'],
        ego_Y0=he['Y0'], ego_A0=he['A0'],
        ego_v0_jump=float(np.linalg.norm(ed[0]) / DT - np.hypot(eh[-1, 3], eh[-1, 4])),
        ego_path_m=e_len, agent_path_m=a_len,
        ego_mean_speed=e_len / HORIZON_S, agent_mean_speed=a_len / HORIZON_S,
        outcome_danger=float(m['outcome_danger']), has_collision=float(bool(m['has_collision'])),
        offroad_frac_road=float(m.get('offroad_frac_road', np.nan)),
        agent_offroad_frac_road=float(m.get('agent_offroad_frac_road', np.nan)),
        min_center_dist=V.min_dist_over_time(ep, ap),
        ego_max_speed_mps=sp_mx / DT, ego_max_acc_mps2=ac_mx / (DT * DT), ego_acc_exceed_frac=ac_ex,
        ego_dxdy=np.asarray(ed, np.float32), agent_dxdy=np.asarray(ad, np.float32),
    )


def stack_records(recs: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """ Sample by Sample dict  List →  One array per key."""
    return {k: np.stack([np.asarray(r[k]) for r in recs]) for k in recs[0]}


# ──  Generate and Dropboard ────────────────────────────────────────────────────────────────

def save_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    """ Write a temporary file and change your name. npz It’s being used for a rerun.."""
    tmp = path.parent / (path.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def load_part(path: Path, signature: str) -> Dict[str, np.ndarray]:
    """ reading finished arm; signing (configuration)/ Sample/Re-use denied if not compatible."""
    z = np.load(path, allow_pickle=False)
    if str(z['signature']) != signature:
        raise SystemExit(f'[err] {path} comes from a run with different settings; choose another --out or move the file')
    return {k: z[k] for k in z.files}


def run_arm(diff: Any, name: str, extra: dict, samples: List[dict], ctx: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """ Run an arm. seed_base+gidx), Write as soon as you read parts/<name>.npz."""
    part = ctx['out'] / 'parts' / f'{name}.npz'
    sig = json.dumps(dict(arm=name, extra={k: repr(v) for k, v in sorted(extra.items())},
                          **ctx['sig_common']), sort_keys=True)
    if part.exists():
        z = load_part(part, sig)
        logger.info(f'  [{name}] loaded from {part} (run {z["run_id"]})')
        return z
    kw = dict(V.COMMON, **extra)
    recs, t0 = [], time.time()
    for gidx, s in enumerate(samples):
        torch.manual_seed(ctx['seed_base'] + gidx)
        gen = diff.sdedit_with_full_guidance_phase2(
            s['x0'], s['cond'], ego_history=s['ego_hist_t'], agent_history=s['agent_hist_t'],
            lane_polylines=s['lane_t'], debug=False, **kw)
        g = gen.detach().cpu().numpy()[0]
        recs.append(readout(g[:120].reshape(N_T, 2), g[120:].reshape(N_T, 2), s, ctx['soft_cfg'], ctx['danger_cfg']))
    arrays = stack_records(recs)
    arrays.update(signature=np.asarray(sig), run_id=np.asarray(ctx['run_id']),
                  seconds=np.asarray(time.time() - t0))
    save_npz(part, arrays)
    logger.info(f'  [{name}] {len(samples)} scenes, {time.time() - t0:.1f}s')
    return arrays


# ──  Summary ──────────────────────────────────────────────────────────────────────

SCALAR_SKIP = ('ego_dxdy', 'agent_dxdy', 'signature', 'run_id', 'seconds')


def summarize(parts: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Any]:
    """ Average of the average of the average of the average readings per arm/ median;new arm to relative base  Average of sample-by-sampling differences."""
    out: Dict[str, Any] = {}
    base = parts.get('base')
    for name, z in parts.items():
        d: Dict[str, Any] = {}
        for k, v in z.items():
            if k in SCALAR_SKIP or v.ndim != 1:
                continue
            d[k] = dict(mean=float(np.nanmean(v)), median=float(np.nanmedian(v)))
            if base is not None and name not in ('base', 'gt'):
                d[k]['paired_minus_base_mean'] = float(np.nanmean(v - base[k]))
        d['n'] = int(len(z['outcome_danger']))
        if 'run_id' in z:
            d['run_id'] = str(z['run_id'])
            d['seconds'] = float(z['seconds'])
        out[name] = d
    return out


def fmt_line(name: str, d: Dict[str, Any]) -> str:
    """ Summary of line."""
    g = lambda k: d[k]['mean']  # noqa: E731
    return (f'{name:>14}  α_hard ego/agt={g("alpha_hard_ego_T"):+6.2f}/{g("alpha_hard_agent_T"):+6.2f}°  '
            f'α_soft ego/agt={g("alpha_soft_ego_T"):+6.2f}/{g("alpha_soft_agent_T"):+6.2f}°  '
            f'danger={g("outcome_danger"):.3f}  coll={g("has_collision") * 100:4.0f}%  '
            f'gg={g("min_center_dist"):.2f}m  v_ego/agt={g("ego_mean_speed"):.2f}/{g("agent_mean_speed"):.2f}m/s  '
            f'accMx={g("ego_max_acc_mps2"):.2f}  off ego/agt={g("offroad_frac_road") * 100:.0f}/'
            f'{g("agent_offroad_frac_road") * 100:.0f}%')


# ──  Main Process ────────────────────────────────────────────────────────────────────

def parse_floats(text: str) -> List[float]:
    """'-30,30' → [-30.0, 30.0]。"""
    return [float(x) for x in text.split(',') if x.strip()]


_NUM_LIST = re.compile(r'^[+-]?\d*\.?\d+(,[+-]?\d*\.?\d+)*$')


def join_list_args(argv: List[str]) -> List[str]:
    """argparse Yes. '--targets -30,30' - Yes. '-30,30'  as options name;list here as a value list '--targets=-30,30'."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] in ('--targets', '--steps', '--step') and i + 1 < len(argv) and _NUM_LIST.match(argv[i + 1]):
            out.append(f'{argv[i]}={argv[i + 1]}')
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(['git', '-C', str(GNN), 'rev-parse', 'HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--phase', choices=['pilot', 'main'], required=True)
    ap.add_argument('--seed-base', type=int, default=1000)
    ap.add_argument('--n', type=int, default=None, help='number of scenes (default: 30 for pilot, 150 for main)')
    ap.add_argument('--steps', default='0.5,1,2', help='guidance step sizes compared by the pilot phase')
    ap.add_argument('--targets', default=None, help='target angles in degrees (default: -30,30 for pilot, -30,-15,0,15,30 for main)')
    ap.add_argument('--step', type=float, default=None, help='guidance step size of the main phase (required there)')
    ap.add_argument('--out', default=None, help='default: $DIFFSVO_RESULTS_DIR/svo_targets/seed<seed-base>, with the prefix pilot_ in the pilot phase')
    ap.add_argument('--device', default='cuda', help='cuda / cuda:N / cpu')
    ap.add_argument('--threads', type=int, default=4, help='number of torch CPU threads')
    ap.add_argument('--max-load', type=int, default=1000, help='maximum number of pair files to scan')
    ap.add_argument('--acc-smooth', type=int, default=None,
                    help='odd smoothing window, in frames, applied before SVO events are counted; '
                         'the paper uses 1 (default: 5)')
    args = ap.parse_args(join_list_args(sys.argv[1:]))

    logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stdout)
    torch.set_num_threads(args.threads)
    n = args.n if args.n is not None else (30 if args.phase == 'pilot' else 150)
    targets = parse_floats(args.targets) if args.targets else ([-30.0, 30.0] if args.phase == 'pilot'
                                                                else [-30.0, -15.0, 0.0, 15.0, 30.0])
    steps = parse_floats(args.steps)
    if args.phase == 'main' and args.step is None:
        ap.error('--phase main requires --step')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        ap.error('CUDA is not available; add --device cpu')
    out = Path(args.out) if args.out else Path(C.EVAL_RESULTS_DIR) / 'svo_targets' / f'{"pilot_" if args.phase == "pilot" else ""}seed{args.seed_base}'
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    run_id = f'{socket.gethostname()}:{os.getpid()}:{time.strftime("%Y%m%d-%H%M%S")}'
    t_all = time.time()

    V.DEVICE = device   # V.precompute_samples  Read module level DEVICE
    det = V.set_determinism(True)
    soft_cfg = default_svo_soft_cfg()
    if args.acc_smooth is not None:
        soft_cfg = dict(soft_cfg, acc_smooth=int(args.acc_smooth))
    arms = build_arms(args.phase, steps, targets, args.step, soft_cfg)
    logger.info(f'[cfg] phase={args.phase} n={n} seed_base={args.seed_base} device={device} threads={torch.get_num_threads()} '
                f'determinism={det} arms={[a for a, _ in arms]} out={out} run_id={run_id}')

    t0 = time.time()
    ds = E.SimpleEvalDataset(V.PD, V.DP, max_samples=args.max_load, exclude_truncated=True, fix_agent_alignment=True)
    idxs, gt_min = V.select_close_subset(ds, GT_THRESH, n)
    if len(idxs) < n:
        logger.warning(f'[warn] found {len(idxs)} of {n} scenes; raise --max-load')
    gnn, cond_enc, diff, _head, lane_enc = E.load_models(V.CKPT, device, use_agent_xy=False)
    samples = V.precompute_samples(ds, idxs, gnn, cond_enc, lane_enc, 1)
    logger.info(f'[load] {len(samples)} scenes encoded in {time.time() - t0:.1f}s')

    ctx = dict(out=out, seed_base=args.seed_base, soft_cfg=soft_cfg, danger_cfg=E.DangerScoreConfig(), run_id=run_id,
               sig_common=dict(n=len(samples), idxs=[int(i) for i in idxs], seed_base=args.seed_base,
                               device=str(device), ckpt=V.CKPT, common={k: repr(v) for k, v in V.COMMON.items()},
                               soft_cfg=soft_cfg))

    # GT  Same caliber reading (no generation, with equipment)/seed Not relevant)
    gt_recs = []
    for s in samples:
        x0 = s['x0'].detach().cpu().numpy()[0]
        gt_recs.append(readout(x0[:120].reshape(N_T, 2), x0[120:].reshape(N_T, 2), s, soft_cfg, ctx['danger_cfg']))
    parts: Dict[str, Dict[str, np.ndarray]] = {'gt': stack_records(gt_recs)}
    save_npz(out / 'parts' / 'gt.npz', dict(parts['gt'], idxs=np.asarray(idxs), gt_min=np.asarray(gt_min),
                                            present_gap=np.asarray([s['present_gap'] for s in samples])))

    for name, extra in arms:
        parts[name] = run_arm(diff, name, extra, samples, ctx)

    summ = summarize(parts)
    run_ids = sorted({summ[a]['run_id'] for a, _ in arms})
    payload = dict(
        meta=dict(phase=args.phase, n=len(samples), seed_base=args.seed_base, device=str(device),
                  threads=torch.get_num_threads(), determinism=det, idxs=[int(i) for i in idxs],
                  gt_min=[float(x) for x in gt_min], steps=steps if args.phase == 'pilot' else [args.step],
                  targets=targets, soft_cfg=soft_cfg, main_cfg=MAIN_CFG, ckpt=V.CKPT,
                  common={k: repr(v) for k, v in V.COMMON.items()},
                  arms={a: {k: repr(v) for k, v in e.items()} for a, e in arms},
                  torch=torch.__version__, cuda_device=(torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu'),
                  src_md5={f: md5(GNN / f) for f in SRC_FILES}, git_head=git_head(),
                  run_ids=run_ids, all_arms_same_process=len(run_ids) == 1,
                  total_seconds=time.time() - t_all,
                  readout_note='α The last frame is all over the future. 0..seam_skip  Frame;ego  Initial amount from historical real-time hard count,agent  Initial 0;'
                               'hard/soft  Use soft_cfg It’s... dth/ath/acc_smooth;hard_s1  Use svo_readout.ACC_SMOOTH_DEFAULT'),
        arms=summ,
    )
    with open(out / 'summary.json', 'w') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info(f'[saved] {out / "summary.json"}  ({time.time() - t_all:.1f}s)')
    for name in ['gt'] + [a for a, _ in arms]:
        logger.info(fmt_line(name, summ[name]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
