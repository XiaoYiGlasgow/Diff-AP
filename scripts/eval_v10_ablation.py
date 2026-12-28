#!/usr/bin/env python3
"""Table VII:Diff-AP guidance  Component digestion and parameter sensitivity.

 scenes, seeds and sampling settings and scripts/eval_v10_threeway_closesubset.py  Same:GT  Minimum centre distance < 8 m It’s...
 Front 150 A sample of seeds for each scene. 1000 +  List serial numbers, all brackets shared,k=50,chunk=1.

Slotting (one factor for each tranche to change the main configuration)):
  A0_full          :  Complete methodology
  A1_wo_danger     : proximity_objective='softmin'(Go on. danger  Entries, keep the distance reach  Present. 3m)
  A2_wo_unclamp    : disable_safety_clamp=False( Enable gradient unitization and cut)
  A8_tvs           : time_varying_scale=True( Time long step to schedule alternative constant steps)
  A3_wo_proj       : kinematic_projection=False(No sports constraints.)
  A4_soft_kin      : kinematic_projection=False + lambda_kinematic=0.3( Soft penalty instead of hard projection)
  A5_wo_svo        : svo_weight=0(Go on. SVO  Right.)
  A6_wo_lane       : lane_weight=0(Go on. lane  Right.)
  A7_social_force  : svo_config= Default SvoTorchConfig()(δ0=0.2, Open social force)
  B1-B4            :  Parameter sensitivity:danger_score_weight 2/10, magnitude_cap 0.5/2.0

 Write on completion of each tranche parts/<run-id>/{name}.json; Autorun when input, code and running configuration are consistent.
♪ And then finally merge it into ♪ eval_v10_ablation.json. Device by CUDA_VISIBLE_DEVICES  Assign.

 Usage:
  python scripts/eval_v10_ablation.py
  python scripts/eval_v10_ablation.py --n_close 10 --arms A0_full,A5_wo_svo
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np  # noqa: E402
import torch  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / 'models', _REPO / 'utils', _REPO / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import config as C  # noqa: E402
GNN = _REPO  #  Compatible with original scripts GNN  References
import eval_v9_svo as E  # noqa: E402
import eval_v10_threeway_closesubset as V  # noqa: E402

OUT = Path(C.EVAL_RESULTS_DIR) / 'v10_ablation_closesubset_chunk1'

# with Table III  Same scene and sampling settings
N_CLOSE, GT_THRESH, MAX_LOAD, CHUNK, SEED_BASE = 150, 8.0, 1000, 1, 1000


def make_ablation_configs():
    """ Main Configuration From V.make_configs(), Modify a factor per tranche."""
    d_base = dict(V.make_configs())['D_danger_s1_cap1_notvs']
    return [
        ('A0_full', dict(d_base)),
        ('A1_wo_danger', dict(d_base, proximity_objective='softmin')),
        ('A2_wo_unclamp', dict(d_base, disable_safety_clamp=False)),
        ('A8_tvs', dict(d_base, time_varying_scale=True)),
        ('A3_wo_proj', dict(d_base, kinematic_projection=False)),
        ('A4_soft_kin', dict(d_base, kinematic_projection=False, lambda_kinematic=0.3)),
        ('A5_wo_svo', dict(d_base, svo_weight=0.0)),
        ('A6_wo_lane', dict(d_base, lane_weight=0.0)),
        ('A7_social_force', dict(d_base, svo_config=E.SvoTorchConfig())),  # δ0=0.2  Default Open
        #  Parameter sensitivity
        ('B1_wd2', dict(d_base, danger_score_weight=2.0)),
        ('B2_wd10', dict(d_base, danger_score_weight=10.0)),
        ('B3_cap05', dict(d_base, magnitude_cap=0.5)),
        ('B4_cap2', dict(d_base, magnitude_cap=2.0)),
    ]


def np_clean(per):
    return [{k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
             for k, v in p.items()} for p in per]


def run_signature(samples, idxs, dataset, deterministic):
    digest = hashlib.sha256()
    for idx, sample in zip(idxs, samples):
        row = dataset.data_list[idx]
        digest.update(repr((idx, row['scenario_name'], row['key_agent_id'])).encode())
        for field in ('x0', 'cond', 'ego_hist_t', 'agent_hist_t', 'lane_t', 'agent_fut_gt', 'gt_min'):
            value = sample[field]
            if isinstance(value, torch.Tensor):
                value = value.detach().cpu().numpy()
            digest.update(np.asarray(value).tobytes())
    input_digest = digest.hexdigest()

    with open(V.CKPT, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    for path in sorted([Path(__file__), Path(V.__file__), Path(E.__file__),
                        *(_REPO / 'models').glob('*.py'), *(_REPO / 'utils').glob('*.py')]):
        digest.update(path.read_bytes())

    settings = dict(inputs=input_digest, seed_base=SEED_BASE, chunk=CHUNK,
                    deterministic=deterministic, device=str(V.DEVICE),
                    device_model=(torch.cuda.get_device_name(V.DEVICE) if V.DEVICE.type == 'cuda'
                                  else platform.machine()),
                    host=platform.node(),
                    torch=torch.__version__, cuda=torch.version.cuda, threads=torch.get_num_threads(),
                    sampling=V.COMMON, arms=make_ablation_configs())
    digest.update(json.dumps(settings, sort_keys=True, default=repr).encode())
    return digest.hexdigest()


def read_part(path, signature):
    try:
        payload = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) and payload.get('run_signature') == signature else None


def write_json(path, payload):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(payload, handle, indent=1, ensure_ascii=False)
            handle.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def main():
    configs = make_ablation_configs()
    ap = argparse.ArgumentParser(description='Table VII guidance ablation')
    ap.add_argument('--n_close', type=int, default=N_CLOSE, help='number of close-interaction scenes')
    ap.add_argument('--arms', default='', help='comma-separated subset of: ' + ', '.join(n for n, _ in configs))
    ap.add_argument('--output_dir', type=Path, default=OUT)
    args = ap.parse_args()
    wanted = set(args.arms.split(',')) if args.arms else {n for n, _ in configs}
    unknown = wanted - {n for n, _ in configs}
    if unknown:
        ap.error(f'unknown arms: {sorted(unknown)}')
    print(f'[ablation] checkpoint = {V.CKPT}')
    print(f'[ablation] N={args.n_close} gt_thresh<{GT_THRESH}m chunk={CHUNK} seed_base={SEED_BASE}')
    det_on = V.set_determinism(True)

    print('[1] Loading scenes ...', flush=True)
    ds = E.SimpleEvalDataset(V.PD, V.DP, max_samples=MAX_LOAD,
                             exclude_truncated=True, fix_agent_alignment=True)
    idxs, gt_min = V.select_close_subset(ds, GT_THRESH, args.n_close)
    if not idxs:
        raise SystemExit(f'No eligible scenes. Check pair and feature paths: {V.DP}, {V.PD}')
    print(f'[1] {len(idxs)} close-interaction scenes, mean recorded minimum gap {np.mean(gt_min):.2f} m', flush=True)

    print('[2] Loading the model and encoding the scenes ...', flush=True)
    gnn, cond_enc, diff, _head, lane_enc = E.load_models(V.CKPT, V.DEVICE, use_agent_xy=False)
    V._DIFF['model'] = diff
    danger_cfg = E.DangerScoreConfig()
    samples = V.precompute_samples(ds, idxs, gnn, cond_enc, lane_enc, CHUNK)
    print(f'[2] {len(samples)} scenes encoded', flush=True)

    signature = run_signature(samples, idxs, ds, det_on)
    parts = args.output_dir / 'parts' / signature[:16]
    parts.mkdir(parents=True, exist_ok=True)

    print(f'[3] Evaluating ablation and sensitivity arms; parts: {parts}', flush=True)
    t0 = time.time()
    summaries, persample = [], {}
    for name, extra in configs:
        part = parts / f'{name}.json'
        payload = read_part(part, signature)
        if payload is not None:
            summaries.append(payload['summary'])
            persample[name] = payload['per']
            print(f'  [{name}] loaded from {part}', flush=True)
            continue
        if name not in wanted:
            continue
        tc = time.time()
        per = V.run_config(name, extra, samples, danger_cfg, SEED_BASE)
        s = V.summarize(name, per)
        per_c = np_clean(per)
        write_json(part, dict(run_signature=signature, summary=s, per=per_c))
        summaries.append(s)
        persample[name] = per_c
        print(f'  [{name}] done  DANGER={s["danger_mean"]:.2f}±{s["danger_std"]:.2f}  '
              f'gg={s["gg_mean"]:.2f}  coll_gen={s["coll_genuine"]*100:.0f}%  '
              f'offr={s["offr_mean"]*100:.0f}%  accMx={s["ac_mx_mean"]:.3f}  '
              f'({time.time()-tc:.0f}s)', flush=True)
    seconds = time.time() - t0

    V.print_report(gt_min, summaries, seconds)

    payload = dict(
        meta=dict(run_signature=signature, device=str(V.DEVICE), threads=torch.get_num_threads(),
                  n_close=len(samples), gt_thresh=GT_THRESH, seed_base=SEED_BASE,
                  deterministic=det_on, checkpoint=V.CKPT, k=V.COMMON['k'], chunk=CHUNK,
                  seed_near_m=V.SEED_NEAR_M, seed_min_frame=V.SEED_MIN_FRAME,
                  gt_min_mean=float(np.mean(gt_min)), seconds=seconds,
                  note='ablation of D_danger_s1_cap1_notvs, single-variable per arm'),
        summaries=summaries, persample=persample,
    )
    jp = args.output_dir / 'eval_v10_ablation.json'
    write_json(jp, payload)
    print(f'\n[saved] {jp}', flush=True)


if __name__ == '__main__':
    main()
