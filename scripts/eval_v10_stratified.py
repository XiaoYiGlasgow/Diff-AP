#!/usr/bin/env python3
"""Stratified evaluation of Diff-AP: Tables V and VI.

The 330 benchmark scenes span three interaction types and four initial-gap bands and are
listed in benchmarks/table_v_scenes.json. Each scene keeps its index `gidx` in the source
pool, and its noise seed is `seed_base + gidx`, so any subset or shard draws the same noise.

Usage:
    python scripts/eval_v10_stratified.py                     # all 330 scenes
    python scripts/eval_v10_stratified.py --shard 0/3         # one of three parallel shards
    python scripts/eval_v10_stratified.py --merge 3           # combine the three shards
    python scripts/eval_v10_stratified.py --from_pool --quota 25   # stratify your own dataset

Outputs in --output_dir: eval_v10_stratified.json (Table V, plus the off-road and
acceleration columns of Table VI) and ego_trajectories.npz (input of the Table VI JSD).
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np  # noqa: E402
import torch  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / 'models', _REPO / 'utils', _REPO / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import config as C  # noqa: E402
import eval_v9_svo as E  # noqa: E402
import eval_v10_threeway_closesubset as V  # noqa: E402
import realism_jsd as J  # noqa: E402

DT = 0.1
CFG_KEY = 'D_danger_s1_cap1_notvs'
GAP_BANDS = [(0, 10), (10, 20), (20, 40), (40, 1e9)]
GAP_LABELS = ['<10', '10-20', '20-40', '>=40']
TYPES = list(J.TYPES)
SCENE_LIST = _REPO / 'benchmarks/table_v_scenes.json'
PAPER_OVERSAMPLE = {('oncoming', 2): 40, ('same', 2): 40}


# ── Scene selection ─────────────────────────────────────────────────────────

def load_listed_scenes(path: Path) -> Tuple[E.SimpleEvalDataset, List[dict]]:
    """Load the listed pair files; each dataset position maps to one listed scene."""
    scenes = json.loads(path.read_text())
    dataset = E.SimpleEvalDataset.__new__(E.SimpleEvalDataset)
    dataset.data_list = [E._load_single_sample((str(Path(V.DP) / s['file']), V.PD, True, True))
                         for s in scenes]
    missing = [s['file'] for s, d in zip(scenes, dataset.data_list) if d is None]
    if missing:
        raise SystemExit(f'{len(missing)} listed scenes not found under {V.DP}, e.g. {missing[0]}')
    return dataset, scenes


def gap_band(gap: float) -> int:
    return next(i for i, (low, high) in enumerate(GAP_BANDS) if low <= gap < high)


def stratify_pool(dataset, quota: int, oversample: Dict[tuple, int]) -> List[dict]:
    """Pick `quota` scenes per type, round-robin over gap bands in ascending index order."""
    buckets = defaultdict(list)
    for i in range(len(dataset)):
        row = dataset[i]
        gap = float(np.linalg.norm(row['ego_history'][-1, :2].numpy() - row['agent_history'][-1, :2].numpy()))
        cls = J.classify(row['ego_future_gt'].numpy(), row['agent_future_gt'].numpy())
        buckets[cls, gap_band(gap)].append(i)
    picks = []
    for cls in TYPES:
        queues = [list(buckets[cls, b]) for b in range(len(GAP_BANDS))]
        chosen: List[Tuple[int, int]] = []
        while len(chosen) < quota and any(queues):
            for band, queue in enumerate(queues):
                if queue and len(chosen) < quota:
                    chosen.append((queue.pop(0), band))
        for band, queue in enumerate(queues):
            while queue and sum(b == band for _, b in chosen) < oversample.get((cls, band), 0):
                chosen.append((queue.pop(0), band))
        picks += [dict(gidx=i, cls=cls, pg_bin=band) for i, band in chosen]
    return picks


# ── Per-scene metrics ───────────────────────────────────────────────────────

def min_ttc(ego: np.ndarray, key: np.ndarray) -> float:
    """Minimum centre distance over closing speed along the line of sight, in seconds."""
    rel = ego - key
    dist = np.linalg.norm(rel, axis=-1)
    velocity = np.diff(rel, axis=0) / DT
    closing = -(rel[:-1] / (dist[:-1, None] + 1e-6) * velocity).sum(-1)
    return float(np.where(closing > 1e-3, dist[:-1] / (closing + 1e-6), np.inf).min())


def pet(ego: np.ndarray, key: np.ndarray) -> float:
    """Arrival-time difference at the closest pair of path points, in seconds."""
    dist = np.linalg.norm(ego[:, None] - key[None], axis=-1)
    i, j = np.unravel_index(int(dist.argmin()), dist.shape)
    return float(abs(i - j) * DT)


def evaluate_scene(sample: dict, scene: dict, cfg: dict, danger_cfg) -> Tuple[dict, np.ndarray, np.ndarray]:
    ego_dx, key_dx = V.diff_generate(sample, cfg).reshape(2, 60, 2)
    ego = V.recon_pos(ego_dx, sample['ego_hist_np'][-1, :2])
    key = V.recon_pos(key_dx, sample['agent_hist_np'][-1, :2])
    recorded_dx = V.recorded_ego_increments(sample)
    history = (sample['ego_hist_np'], sample['agent_hist_np'])
    generated = E.eval_single(*history, ego_dx, sample['agent_fut_gt'], danger_cfg,
                              lane_segs=sample['lane_np'], gen_agent_dxdy=key_dx)
    recorded = E.eval_single(*history, recorded_dx, sample['agent_fut_gt'], danger_cfg,
                             lane_segs=sample['lane_np'])
    danger, gt_danger = float(generated['outcome_danger']), float(recorded['outcome_danger'])
    tmin = V.argmin_time(ego, key)
    sp_mx, ac_mx, ac_ex = V.accel_stats(ego_dx)
    row = dict(
        gidx=scene['gidx'], cls=scene['cls'], pg_bin=scene['pg_bin'],
        present_gap=sample['present_gap'], gt_min=sample['gt_min'],
        danger=danger, gt_danger=gt_danger, delta_danger=danger - gt_danger,
        coll=bool(generated['has_collision']), gg=V.min_dist_over_time(ego, key), tmin=tmin,
        min_ttc=min_ttc(ego, key), pet=pet(ego, key),
        severity=float(np.linalg.norm(ego_dx[tmin] / DT - key_dx[tmin] / DT)),
        offr=float(generated.get('offroad_frac_road', np.nan)),
        ag_offr=float(generated.get('agent_offroad_frac_road', np.nan)),
        sp_mx=sp_mx, ac_mx=ac_mx, ac_ex=ac_ex,
    )
    return row, ego_dx, recorded_dx


# ── Summary ─────────────────────────────────────────────────────────────────

def _ci95(values: np.ndarray) -> float:
    return float(1.96 * values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float('nan')


def summarize_group(rows: List[dict]) -> dict:
    col = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0] if k != 'cls'}
    ttc = col['min_ttc'][np.isfinite(col['min_ttc'])]
    return dict(
        n=len(rows),
        delta_danger=float(col['delta_danger'].mean()), delta_danger_ci=_ci95(col['delta_danger']),
        danger=float(col['danger'].mean()), gt_danger=float(col['gt_danger'].mean()),
        coll=float(col['coll'].mean()), coll_ci=_ci95(col['coll']),
        gg=float(col['gg'].mean()), gg_median=float(np.median(col['gg'])),
        min_ttc=float(ttc.mean()) if len(ttc) else float('nan'),
        pet=float(col['pet'].mean()), severity=float(col['severity'].mean()),
        offr=float(np.nanmean(col['offr'])), ag_offr=float(np.nanmean(col['ag_offr'])),
        ac_mx=float(col['ac_mx'].mean()),
    )


def summarize(rows: List[dict]) -> dict:
    by_type = {c: [r for r in rows if r['cls'] == c] for c in TYPES}
    groups = {f'{c}·{GAP_LABELS[b]}': [r for r in rs if r['pg_bin'] == b]
              for c, rs in by_type.items() for b in range(len(GAP_BANDS))}
    return dict(groups={k: summarize_group(v) for k, v in groups.items() if v},
                per_class={k: summarize_group(v) for k, v in by_type.items() if v},
                overall=summarize_group(rows))


def print_summary(summary: dict) -> None:
    print(f'{"group":>18} {"n":>4} {"delta danger":>14} {"flip":>6} {"danger":>7} {"recorded":>8} '
          f'{"gap mean (median)":>18} {"TTC":>5} {"PET":>5} {"severity":>8} {"ego off":>8} {"key off":>8} {"acc":>5}')
    for name, s in [*summary['groups'].items(), *summary['per_class'].items(), ('overall', summary['overall'])]:
        print(f'{name:>18} {s["n"]:>4} {s["delta_danger"]:>7.2f}±{s["delta_danger_ci"]:<6.2f} '
              f'{100 * s["coll"]:>5.1f}% {s["danger"]:>7.2f} {s["gt_danger"]:>8.2f} '
              f'{s["gg"]:>9.2f} ({s["gg_median"]:>6.2f}) {s["min_ttc"]:>5.2f} {s["pet"]:>5.2f} '
              f'{s["severity"]:>8.2f} {100 * s["offr"]:>7.1f}% {100 * s["ag_offr"]:>7.1f}% {s["ac_mx"] / DT ** 2:>5.1f}')


def write_outputs(out: Path, meta: dict, rows: List[dict], generated: np.ndarray, recorded: np.ndarray) -> None:
    order = np.argsort([r['gidx'] for r in rows], kind='stable')
    rows, generated, recorded = [rows[i] for i in order], generated[order], recorded[order]
    classes = np.array([r['cls'] for r in rows])
    summary = summarize(rows)
    print_summary(summary)
    J.print_jsd(J.ego_jsd({CFG_KEY: generated}, recorded, classes))
    np.savez_compressed(out / 'ego_trajectories.npz', gt=recorded, classes=classes,
                        gidx=np.array([r['gidx'] for r in rows]), **{CFG_KEY: generated})
    path = out / 'eval_v10_stratified.json'
    path.write_text(json.dumps(dict(meta=meta, **summary, persample=rows), indent=1, ensure_ascii=False) + '\n')
    print(f'\n[saved] {path}')


def parse_shard(text: str) -> Tuple[int, int]:
    index, _, count = text.partition('/')
    if not (index.isdigit() and count.isdigit() and int(index) < int(count)):
        raise SystemExit(f'--shard expects i/N with 0 <= i < N, got {text!r}')
    return int(index), int(count)


def shard_paths(out: Path, index: int, count: int) -> Tuple[Path, Path]:
    stem = out / f'shard{index}of{count}'
    return stem.with_suffix('.json'), stem.with_suffix('.npz')


def merge_shards(out: Path, count: int) -> None:
    rows, generated, recorded, metas = [], [], [], []
    for index in range(count):
        json_path, npz_path = shard_paths(out, index, count)
        payload = json.loads(json_path.read_text())
        rows += payload['persample']
        metas.append(payload['meta'])
        with np.load(npz_path) as data:
            generated.append(data['generated'])
            recorded.append(data['recorded'])
    if len({r['gidx'] for r in rows}) != len(rows):
        raise SystemExit('Shards overlap; rerun them with the same --shard count.')
    meta = dict(metas[0], n=len(rows), shards=count, seconds=sum(m['seconds'] for m in metas))
    write_outputs(out, meta, rows, np.concatenate(generated), np.concatenate(recorded))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scene_list', type=Path, default=SCENE_LIST)
    ap.add_argument('--limit', type=int, default=0, help='evaluate only the first N listed scenes')
    ap.add_argument('--from_pool', action='store_true', help='select scenes from all pairs in the data directory')
    ap.add_argument('--quota', type=int, default=100, help='scenes per interaction type with --from_pool')
    ap.add_argument('--shard', default='', help='i/N: evaluate every N-th scene starting from i')
    ap.add_argument('--merge', type=int, default=0, help='combine N finished shards and exit')
    ap.add_argument('--seed_base', type=int, default=1000)
    ap.add_argument('--output_dir', type=Path, default=Path(C.EVAL_RESULTS_DIR) / 'v10_stratified')
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge_shards(args.output_dir, args.merge)
        return

    deterministic = V.set_determinism(True)
    if args.from_pool:
        dataset = E.SimpleEvalDataset(V.PD, V.DP, exclude_truncated=True, fix_agent_alignment=True)
        scenes = stratify_pool(dataset, args.quota, PAPER_OVERSAMPLE if args.quota == 100 else {})
        positions = [s['gidx'] for s in scenes]
    else:
        dataset, scenes = load_listed_scenes(args.scene_list)
        positions = list(range(len(scenes)))
    if args.limit:
        positions, scenes = positions[:args.limit], scenes[:args.limit]
    shard = parse_shard(args.shard) if args.shard else None
    if shard:
        positions, scenes = positions[shard[0]::shard[1]], scenes[shard[0]::shard[1]]
    if not scenes:
        raise SystemExit(f'No scenes selected. Check pair and feature paths: {V.DP}, {V.PD}')
    print(f'[scenes] {len(scenes)} selected, checkpoint = {V.CKPT}', flush=True)

    gnn, cond_enc, diffusion, _, lane_enc = E.load_models(V.CKPT, V.DEVICE, use_agent_xy=False)
    V._DIFF['model'] = diffusion
    samples = V.precompute_samples(dataset, positions, gnn, cond_enc, lane_enc, 1)
    cfg, danger_cfg = dict(V.make_configs())[CFG_KEY], E.DangerScoreConfig()
    rows, generated, recorded, start = [], [], [], time.time()
    for i, (sample, scene) in enumerate(zip(samples, scenes), 1):
        torch.manual_seed(args.seed_base + scene['gidx'])
        row, ego_dx, recorded_dx = evaluate_scene(sample, scene, cfg, danger_cfg)
        rows.append(row)
        generated.append(ego_dx)
        recorded.append(recorded_dx)
        if i % 10 == 0 or i == len(samples):
            print(f'  {i}/{len(samples)} scenes ({time.time() - start:.0f}s)', flush=True)
    meta = dict(n=len(rows), seed_base=args.seed_base, device=str(V.DEVICE), threads=torch.get_num_threads(),
                deterministic=deterministic, checkpoint=Path(V.CKPT).name, seconds=time.time() - start,
                gap_bands=GAP_LABELS, types=TYPES)
    if shard:
        json_path, npz_path = shard_paths(args.output_dir, *shard)
        json_path.write_text(json.dumps(dict(meta=meta, persample=rows)) + '\n')
        np.savez_compressed(npz_path, generated=np.stack(generated), recorded=np.stack(recorded))
        print(f'[saved] {json_path}')
    else:
        write_outputs(args.output_dir, meta, rows, np.stack(generated), np.stack(recorded))


if __name__ == '__main__':
    main()
