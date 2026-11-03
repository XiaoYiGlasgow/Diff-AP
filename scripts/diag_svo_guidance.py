#!/usr/bin/env python3
"""路线 A（2026-09-16）：SVO guidance 修复的可控性验证 —— pilot（选步长）/ main（剂量-响应）。

方案：plan/svo_guidance_fix_20260916.md（第 3 节实验、第 5 节补充约束）。
臂：
  base               主档 D_danger_s1_cap1_notvs 原样（默认路径，与修复前逐位一致）
  st{step}_tg{tgt}   主档 + svo_measure='soft_cumulative', svo_loss_mode='two_sided',
                     svo_step=step, use_relative_target=False, svo_target_deg=tgt（agent 同目标）
约束（方案 §5）：
  - 全部臂在同一进程内跑，共享一次 V.select_close_subset + V.precompute_samples(chunk=1) 的 samples；
  - 每个样本生成前 torch.manual_seed(seed_base + gidx)；V.set_determinism(True)；
  - 直接调用 diff.sdedit_with_full_guidance_phase2(**dict(V.COMMON, **extra))（V.diff_generate 会重复关键字）。
读数（每臂每样本）：硬累加 α 末帧（跳过未来第 0..4 帧；ego 初始量来自历史，agent 初始 0）、
  软累加 α 末帧（与 guidance 同 cfg）、跳帧后让行/抢行事件数、ego 第 0 帧速度 − 历史末速度、
  ego/agent 平均速度与 6 s 路程、outcome_danger、has_collision、offroad、最小中心距、ego 最大速度/加速度、轨迹。
产物：<out>/parts/<arm>.npz（每臂跑完即写，可续跑；签名不符时拒绝复用）、<out>/parts/gt.npz（GT 同口径读数）、
  <out>/summary.json（每臂各读数均值/中位数）。

用法（cd 到 GNN_Trans 项目根）：
  python scratchpad/diag_svo_guidance_fix_20260916.py --phase pilot [--steps 0.5,1,2] [--targets -30,30] [--n 30]
  python scratchpad/diag_svo_guidance_fix_20260916.py --phase main --step 1 [--targets -30,-15,0,15,30] [--n 150]
  CPU 冒烟：CUDA_VISIBLE_DEVICES="" python ... --device cpu --n 2 --phase pilot --steps 1 --targets -30,30 --out <临时目录>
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

# 必须在 import torch 前设置（cublas 确定性 workspace；CPU 线程数默认 4，保证 CPU 上逐位可复现）
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '4')

import numpy as np  # noqa: E402
import torch  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / 'models', _REPO / 'utils', _REPO / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import config as C  # noqa: E402
GNN = _REPO  # 兼容原脚本内的 GNN 引用
import eval_v10_threeway_closesubset as V  # noqa: E402
import svo_readout as R  # noqa: E402
from svo_torch import (compute_svo_soft_cumulative_torch,  # noqa: E402
                                    default_svo_soft_cfg)

E = V.E
logger = logging.getLogger('diag_svo_guidance_fix')

DT = 0.1                      # 帧间隔 s
HORIZON_S = 6.0               # 未来 60 帧 = 6 s
N_T = 60
MAIN_CFG = 'D_danger_s1_cap1_notvs'
GT_THRESH = 8.0               # close-subset：GT min_dist < 8 m
SRC_FILES = ('utils/svo_torch.py', 'models/danger_diffusion.py')


# ── 臂定义 ────────────────────────────────────────────────────────────────────

def arm_name(step: float, target: float) -> str:
    """臂名，如 st0.5_tg-30、st1_tg+30。"""
    return f'st{step:g}_tg{target:+g}'


def build_arms(phase: str, steps: List[float], targets: List[float], step: float,
               soft_cfg: Dict[str, Any]) -> List[Tuple[str, dict]]:
    """base + 各 (step, target) 组合；新臂 = 主档 + 路线 A 开关（软累加 SVO 与 guidance 同 cfg）。"""
    base = dict(V.make_configs())[MAIN_CFG]
    combos = [(s, t) for s in steps for t in targets] if phase == 'pilot' else [(step, t) for t in targets]
    arms = [('base', dict(base))]
    for s, t in combos:
        arms.append((arm_name(s, t), dict(
            base, svo_measure='soft_cumulative', svo_soft_cfg=dict(soft_cfg),
            svo_loss_mode='two_sided', svo_step=float(s),
            use_relative_target=False, svo_target_deg=float(t))))
    return arms


# ── 读数 ──────────────────────────────────────────────────────────────────────

def hard_cumulative(dxdy: np.ndarray, hist: np.ndarray, cfg: Dict[str, Any]) -> Dict[str, float]:
    """硬累加 SVO（svo_readout.alpha_cumulative），再把未来第 0..seam_skip 帧事件置 0 后重算末帧。"""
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
    """软累加 α 末帧（float64、CPU 计算，与设备无关）；hist=None 表示初始量 0。"""
    d = torch.from_numpy(np.asarray(dxdy, np.float64))
    h = None if hist is None else torch.from_numpy(np.asarray(hist))
    return float(compute_svo_soft_cumulative_torch(d, h, cfg)[-1])


def readout(ed: np.ndarray, ad: np.ndarray, s: dict, soft_cfg: Dict[str, Any], danger_cfg: Any) -> Dict[str, Any]:
    """单样本全部读数；ed/ad 为 (60,2) ego/agent 增量。"""
    eh, ah = s['ego_hist_np'], s['agent_hist_np']
    zero_hist = np.zeros_like(eh)
    s1_cfg = dict(soft_cfg, acc_smooth=R.ACC_SMOOTH_DEFAULT)   # 现行读数口径（计数前不平滑），副读数
    s5_cfg = dict(soft_cfg, acc_smooth=5)                      # 固定 0.5 s 平滑口径，不随 --acc-smooth 变，跨运行可比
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
    """逐样本 dict 列表 → 每键一个数组。"""
    return {k: np.stack([np.asarray(r[k]) for r in recs]) for k in recs[0]}


# ── 生成与落盘 ────────────────────────────────────────────────────────────────

def save_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    """先写临时文件再改名，避免中断留下半个 npz 被续跑误用。"""
    tmp = path.parent / (path.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def load_part(path: Path, signature: str) -> Dict[str, np.ndarray]:
    """读已完成臂；签名（配置/样本/设备）不符时拒绝复用。"""
    z = np.load(path, allow_pickle=False)
    if str(z['signature']) != signature:
        raise SystemExit(f'[err] {path} 的签名与本次运行不符（n/seed/配置/设备不同），请换 --out 或手动移走该文件')
    return {k: z[k] for k in z.files}


def run_arm(diff: Any, name: str, extra: dict, samples: List[dict], ctx: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """跑一个臂（逐样本 seed_base+gidx），读数后立即写 parts/<name>.npz。"""
    part = ctx['out'] / 'parts' / f'{name}.npz'
    sig = json.dumps(dict(arm=name, extra={k: repr(v) for k, v in sorted(extra.items())},
                          **ctx['sig_common']), sort_keys=True)
    if part.exists():
        z = load_part(part, sig)
        logger.info(f'  [{name}] 已存在，跳过（来自 run_id={z["run_id"]}；与本进程不同则跨进程比较不成立）')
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
    logger.info(f'  [{name}] 完成 {len(samples)} 样本，用时 {time.time() - t0:.1f}s', )
    return arrays


# ── 汇总 ──────────────────────────────────────────────────────────────────────

SCALAR_SKIP = ('ego_dxdy', 'agent_dxdy', 'signature', 'run_id', 'seconds')


def summarize(parts: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, Any]:
    """每臂各标量读数的均值/中位数；新臂另给相对 base 的逐样本配对差均值。"""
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
    """一行汇总。"""
    g = lambda k: d[k]['mean']  # noqa: E731
    return (f'{name:>14}  α_hard ego/agt={g("alpha_hard_ego_T"):+6.2f}/{g("alpha_hard_agent_T"):+6.2f}°  '
            f'α_soft ego/agt={g("alpha_soft_ego_T"):+6.2f}/{g("alpha_soft_agent_T"):+6.2f}°  '
            f'danger={g("outcome_danger"):.3f}  coll={g("has_collision") * 100:4.0f}%  '
            f'gg={g("min_center_dist"):.2f}m  v_ego/agt={g("ego_mean_speed"):.2f}/{g("agent_mean_speed"):.2f}m/s  '
            f'accMx={g("ego_max_acc_mps2"):.2f}  off ego/agt={g("offroad_frac_road") * 100:.0f}/'
            f'{g("agent_offroad_frac_road") * 100:.0f}%')


# ── 主流程 ────────────────────────────────────────────────────────────────────

def parse_floats(text: str) -> List[float]:
    """'-30,30' → [-30.0, 30.0]。"""
    return [float(x) for x in text.split(',') if x.strip()]


_NUM_LIST = re.compile(r'^[+-]?\d*\.?\d+(,[+-]?\d*\.?\d+)*$')


def join_list_args(argv: List[str]) -> List[str]:
    """argparse 会把 '--targets -30,30' 里的 '-30,30' 当成选项名；这里把数值列表并成 '--targets=-30,30'。"""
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
    ap.add_argument('--n', type=int, default=None, help='close-subset 样本数（pilot 默认 30，main 默认 150）')
    ap.add_argument('--steps', default='0.5,1,2', help='pilot 的 svo_step 列表')
    ap.add_argument('--targets', default=None, help='目标角列表（pilot 默认 -30,30；main 默认 -30,-15,0,15,30）')
    ap.add_argument('--step', type=float, default=None, help='main 用的单一 svo_step（main 必填）')
    ap.add_argument('--out', default=None, help='默认 eval_results/v10_svo_guidance_fix_20260916/<phase>_s<seed-base>')
    ap.add_argument('--device', default='cuda', help='cuda / cuda:N / cpu')
    ap.add_argument('--threads', type=int, default=4, help='torch CPU 线程数（CPU 上逐位复现须固定）')
    ap.add_argument('--max-load', type=int, default=1000, help='凑 close-subset 时最多加载的 pkl 数')
    ap.add_argument('--acc-smooth', type=int, default=None,
                    help='软累加代理（及 hard/soft 主读数）的计数前平滑窗口；默认沿用 default_svo_soft_cfg()（5）；'
                         '1 = 现行定义（计数前不平滑）。须为奇数')
    args = ap.parse_args(join_list_args(sys.argv[1:]))

    logging.basicConfig(level=logging.INFO, format='%(message)s', stream=sys.stdout)
    torch.set_num_threads(args.threads)
    n = args.n if args.n is not None else (30 if args.phase == 'pilot' else 150)
    targets = parse_floats(args.targets) if args.targets else ([-30.0, 30.0] if args.phase == 'pilot'
                                                                else [-30.0, -15.0, 0.0, 15.0, 30.0])
    steps = parse_floats(args.steps)
    if args.phase == 'main' and args.step is None:
        ap.error('--phase main 必须给 --step')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        ap.error('CUDA 不可用；CPU 运行请加 --device cpu')
    out = Path(args.out) if args.out else GNN / f'eval_results/v10_svo_guidance_fix_20260916/{args.phase}_s{args.seed_base}'
    (out / 'parts').mkdir(parents=True, exist_ok=True)
    run_id = f'{socket.gethostname()}:{os.getpid()}:{time.strftime("%Y%m%d-%H%M%S")}'
    t_all = time.time()

    V.DEVICE = device   # V.precompute_samples 读模块级 DEVICE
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
        logger.warning(f'[warn] close-subset 仅 {len(idxs)}/{n}，可加大 --max-load')
    gnn, cond_enc, diff, _head, lane_enc = E.load_models(V.CKPT, device, use_agent_xy=False)
    samples = V.precompute_samples(ds, idxs, gnn, cond_enc, lane_enc, 1)
    logger.info(f'[load] {len(samples)} 样本（idxs 前 5={idxs[:5]}）数据+模型+condition {time.time() - t0:.1f}s')

    ctx = dict(out=out, seed_base=args.seed_base, soft_cfg=soft_cfg, danger_cfg=E.DangerScoreConfig(), run_id=run_id,
               sig_common=dict(n=len(samples), idxs=[int(i) for i in idxs], seed_base=args.seed_base,
                               device=str(device), ckpt=V.CKPT, common={k: repr(v) for k, v in V.COMMON.items()},
                               soft_cfg=soft_cfg))

    # GT 同口径读数（不生成，与设备/seed 无关）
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
                  readout_note='α 末帧均跳过未来第 0..seam_skip 帧；ego 初始量来自历史真实段硬计数，agent 初始 0；'
                               'hard/soft 用 soft_cfg 的 dth/ath/acc_smooth；hard_s1 用 svo_readout.ACC_SMOOTH_DEFAULT'),
        arms=summ,
    )
    with open(out / 'summary.json', 'w') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info(f'[summary] {out / "summary.json"}  同进程={len(run_ids) == 1}  总用时 {time.time() - t_all:.1f}s')
    for name in ['gt'] + [a for a, _ in arms]:
        logger.info(fmt_line(name, summ[name]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
