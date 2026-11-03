#!/usr/bin/env python3
"""放量 close-subset three-way eval：softmin vs (b)closing vs (c)danger_score。

把三目标从 N=8 诊断放量到 close-subset（GT min_dist<8m，N≥100），降 GPU 非确定性方差给论文可信数：
  - S_softmin_ref            : 旧 softmin 距离目标（拉向接触）
  - C_closing_roles          : (b) closing + 角色不对称（cw30_roles，上一步最优档）
  - D_danger_s1_cap1_notvs   : (c) eval-closed danger_score 稳定档（magnitude_cap=1 + time_varying_scale=False）

降方差：①固定 per-sample SDEdit 噪声 seed（seed_base+gidx，跨 config 共享 → apples-to-apples）；②加大 N；
③torch 确定性开关（不报错则开）。主指标 = eval outcome_danger（(c) 闭合量）+ 真碰撞率（区分生成 vs 种子伪信号，
按 present_gap 分桶）+ offroad(on-road 3m) + accMx(投影守 kin) + gen-gen min_dist 分布。

复用 scripts/eval_v9_svo 的 load/build/SimpleEvalDataset/collate/eval_single + diag_v10_ttc_danger_sweep 的 config。
只读模型，不动训练/eval 生产脚本/viz。GPU 由 CUDA_VISIBLE_DEVICES 指定（用 GPU2）。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

# 必须在 import torch 前设置，才能让 cublas 走确定性 workspace（配合 use_deterministic_algorithms）
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
for _p in (_REPO, _REPO / 'models', _REPO / 'utils', _REPO / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import config as C  # noqa: E402
GNN = _REPO  # 兼容原脚本内的 GNN 引用
import eval_v9_svo as E  # noqa: E402

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DP = C.DANGER_PAIR_DIR            # danger pair 场景（见 docs/DATA.md）
PD = C.PROCESSED_FEATURES_DIR     # 预处理特征
CKPT = C.MAIN_CHECKPOINT          # 主模型权重（见 README 的 Release 下载）

V_MAX, A_MAX = 0.9, 0.06

# 种子伪信号判据：两车起始间距（present_gap）< SEED_NEAR_M 视为「种子已近」，
# 其碰撞/近距非生成产生而是初始条件带来；genuine collision 须 present_gap>=SEED_NEAR_M（起始明显分开）
# 且最近点帧 tmin>=SEED_MIN_FRAME（中段收敛，非首帧即最近后发散）。
SEED_NEAR_M = 5.0
SEED_MIN_FRAME = 5

# gen-gen min_dist 分带（越小越危险）
GG_BANDS = [2.0, 3.0, 5.0, 8.0]

COMMON = dict(
    k=50, svo_target_deg=-45.0, use_relative_target=True,
    use_lowpass=True, lowpass_cutoff_ratio=0.3,
)


def make_configs():
    """三对照档，config 与 diag_v10_ttc_danger_sweep.py 逐字一致（只保留三主线）。"""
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


# ── 几何 / 运动学工具 ────────────────────────────────────────────────────────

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


# ── 确定性设置（降 GPU 非确定性方差；不报错则开） ────────────────────────────

def set_determinism(enable: bool):
    torch.backends.cudnn.benchmark = False
    if not enable:
        return False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        print('[det] use_deterministic_algorithms(True, warn_only=True) 已开 + cudnn.deterministic + '
              f'CUBLAS_WORKSPACE_CONFIG={os.environ.get("CUBLAS_WORKSPACE_CONFIG")}')
        return True
    except Exception as e:  # noqa: BLE001
        print(f'[det] 确定性开关不可用，降级仅 cudnn.deterministic：{e}')
        return False


# ── close-subset 选取 ───────────────────────────────────────────────────────

def select_close_subset(ds, gt_thresh: float, n_close: int):
    """遍历已加载数据集，取 GT min_dist<gt_thresh 的前 n_close 个样本的全局索引。"""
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


# ── 预计算每样本输入（condition 等只算一次，跨 config 复用） ────────────────

def precompute_samples(ds, idxs, gnn, cond_enc, lane_enc, chunk: int):
    """按选中索引分块 build_condition，把每样本推理所需张量+numpy GT 存成 list（跨 config 复用，保证同输入）。"""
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
                agent_fut_gt=agent_fut_gt[i], lane_np=lane_np[i],
                gt_min=min_dist_over_time(e, a), present_gap=present_gap,
            ))
    return samples


# ── 单 config 放量评估 ──────────────────────────────────────────────────────

def run_config(name, extra, samples, danger_cfg, seed_base):
    per = []  # 每样本 dict
    for gidx, s in enumerate(samples):
        torch.manual_seed(seed_base + gidx)  # per-sample 固定噪声，跨 config 共享 → apples-to-apples
        gen = diff_generate(s, extra)
        ego_dxdy = gen[:120].reshape(60, 2)
        agent_dxdy = gen[120:].reshape(60, 2)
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


_DIFF = {}  # 复用已加载模型


def diff_generate(s, extra):
    diff = _DIFF['model']
    gen = diff.sdedit_with_full_guidance_phase2(
        s['x0'], s['cond'],
        ego_history=s['ego_hist_t'], agent_history=s['agent_hist_t'],
        lane_polylines=s['lane_t'], debug=False,
        **COMMON, **extra,
    )
    return gen.detach().cpu().numpy()[0]


# ── 汇总 ────────────────────────────────────────────────────────────────────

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

    seed_near = pg < SEED_NEAR_M               # 种子已近
    seed_far = ~seed_near                       # 起始明显分开
    genuine = coll & seed_far & (tmin >= SEED_MIN_FRAME)  # 真·生成碰撞

    def frac(mask, sub):
        return float(sub[mask].mean()) if mask.sum() else float('nan')

    gg_bands = {f'<{b}m': float((gg < b).mean()) for b in GG_BANDS}
    return dict(
        name=name, n=n,
        danger_mean=float(dang.mean()), danger_std=float(dang.std()),
        danger_median=float(np.median(dang)),
        gg_mean=float(gg.mean()), gg_std=float(gg.std()), gg_median=float(np.median(gg)),
        gg_bands=gg_bands,
        coll_all=float(coll.mean()),
        coll_genuine=float(genuine.mean()),          # 分母=全体（真生成碰撞占比）
        coll_among_seedfar=frac(seed_far, coll),     # 起始分开样本里的碰撞率
        coll_among_seednear=frac(seed_near, coll),   # 种子近样本里的碰撞率
        n_seednear=int(seed_near.sum()), n_seedfar=int(seed_far.sum()),
        present_gap_mean=float(pg.mean()),
        offr_mean=float(np.nanmean(offr)), ag_offr_mean=float(np.nanmean(ag_offr)),
        sp_mx_mean=float(sp_mx.mean()), ac_mx_mean=float(ac_mx.mean()),
        ac_ex_mean=float(ac_ex.mean()),
    )


def print_report(gt_min, summaries, seconds):
    print(f'\n{"="*118}')
    print(f'=== 放量 close-subset three-way eval  N={summaries[0]["n"]}  '
          f'GT_min_dist(close subset) mean={np.mean(gt_min):.2f}  用时 {seconds/60:.1f}min ===')
    print(f'    主指标 = eval outcome_danger（越大越危险）；真碰撞率 coll_gen = present_gap>='
          f'{SEED_NEAR_M}m & tmin>={SEED_MIN_FRAME}（排除种子伪信号）')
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
    print(f'\n  种子分桶: n_seednear(present_gap<{SEED_NEAR_M}m)={summaries[0]["n_seednear"]}  '
          f'n_seedfar={summaries[0]["n_seedfar"]}  '
          f'(present_gap 与 config 无关，各档同分桶)')
    print(f'\n  gen-gen min_dist 分带（累积占比，越小越危险）:')
    band_hdr = '  '.join(f'<{b}m'.rjust(7) for b in GG_BANDS)
    print(f'    {"config":>22}  {band_hdr}  {"median":>7}')
    for s in summaries:
        cells = '  '.join(f'{s["gg_bands"][f"<{b}m"]*100:6.0f}%' for b in GG_BANDS)
        print(f'    {s["name"]:>22}  {cells}  {s["gg_median"]:>6.2f}m')
    print(f'\n  danger 分位: ', '  '.join(
        f'{s["name"]}=median {s["danger_median"]:.2f}' for s in summaries))
    print(f'\n  投影守 kin: ', '  '.join(
        f'{s["name"]}=spdMx {s["sp_mx_mean"]:.2f}/acc>a {s["ac_ex_mean"]*100:.0f}%' for s in summaries))
    print('\n判读: (c)D_danger 若在放量+低方差下仍 eval DANGER 最高 且真碰撞率(coll_gen)可信高、offroad 低、投影守 kin '
          '→ 定 (c) 为论文主方法。coll_all vs coll_gen 差距=种子伪信号占比。')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_close', type=int, default=120, help='close-subset 目标样本数')
    ap.add_argument('--gt_thresh', type=float, default=8.0, help='close-subset 阈值 GT min_dist<')
    ap.add_argument('--max_load', type=int, default=1000, help='最多扫描/加载多少 pkl 以凑够 n_close')
    ap.add_argument('--chunk', type=int, default=16, help='build_condition 分块大小')
    ap.add_argument('--seed_base', type=int, default=1000)
    ap.add_argument('--deterministic', type=int, default=1)
    ap.add_argument('--output_dir', default=str(GNN / 'eval_results/v10_threeway_closesubset'))
    args = ap.parse_args()

    print(f'[eval] checkpoint = {CKPT}')
    print(f'[eval] 放量 close-subset three-way  n_close={args.n_close}  gt_thresh<{args.gt_thresh}m  '
          f'max_load={args.max_load}  seed_base={args.seed_base}')
    det_on = set_determinism(bool(args.deterministic))

    print('[1] 加载数据集（顺序扫描凑 close-subset）...')
    ds = E.SimpleEvalDataset(PD, DP, max_samples=args.max_load,
                             exclude_truncated=True, fix_agent_alignment=True)
    idxs, gt_min = select_close_subset(ds, args.gt_thresh, args.n_close)
    print(f'[1] close-subset: 选中 {len(idxs)} 样本 (GT_min<{args.gt_thresh}m)  '
          f'GT_min mean={np.mean(gt_min):.2f}  min={np.min(gt_min):.2f}  max={np.max(gt_min):.2f}')
    if len(idxs) < args.n_close:
        print(f'[warn] 仅凑到 {len(idxs)}/{args.n_close}，可加大 --max_load（当前 {args.max_load}）')

    print('[2] 加载模型 + 预计算 condition...')
    gnn, cond_enc, diff, _head, lane_enc = E.load_models(CKPT, DEVICE, use_agent_xy=False)
    _DIFF['model'] = diff
    danger_cfg = E.DangerScoreConfig()
    samples = precompute_samples(ds, idxs, gnn, cond_enc, lane_enc, args.chunk)
    print(f'[2] 预计算 {len(samples)} 样本输入完成')

    print('[3] 三档放量评估...')
    t0 = time.time()
    summaries, persample = [], {}
    for name, extra in make_configs():
        tc = time.time()
        per = run_config(name, extra, samples, danger_cfg, args.seed_base)
        s = summarize(name, per)
        summaries.append(s)
        persample[name] = per
        print(f'  [{name}] done  DANGER={s["danger_mean"]:.2f}±{s["danger_std"]:.2f}  '
              f'gg={s["gg_mean"]:.2f}  coll_all={s["coll_all"]*100:.0f}%  '
              f'coll_gen={s["coll_genuine"]*100:.0f}%  ({time.time()-tc:.0f}s)')
    seconds = time.time() - t0

    print_report(gt_min, summaries, seconds)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(
        meta=dict(n_close=len(samples), gt_thresh=args.gt_thresh, seed_base=args.seed_base,
                  deterministic=det_on, checkpoint=CKPT, k=COMMON['k'],
                  seed_near_m=SEED_NEAR_M, seed_min_frame=SEED_MIN_FRAME,
                  gt_min_mean=float(np.mean(gt_min)), seconds=seconds),
        summaries=summaries,
        persample={name: [{k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                           for k, v in p.items()} for p in per]
                   for name, per in persample.items()},
    )
    jp = out / 'eval_v10_threeway_closesubset.json'
    with open(jp, 'w') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f'\n结果已保存: {jp}')


if __name__ == '__main__':
    main()
