#!/usr/bin/env python3
"""v10 guidance 组件消融（IV-G Ablation）：主方法 D_danger_s1_cap1_notvs 的单变量消融 8 档。

复用 scripts/eval_v10_threeway_closesubset.py 的全部基础设施（select_close_subset/
precompute_samples/run_config/summarize），口径与 chunk1 canonical 完全一致：
N=150 close-subset(GT min<8m)、per-sample seed=1000+gidx 跨档共享、deterministic、k=50、chunk=1。

档位（全部 = D 档 dict 单变量修改）：
  A0_full          : D 复跑（sanity anchor，与已有 chunk1 JSON 对比验证口径无漂移）
  A1_wo_danger     : proximity_objective='softmin'（去 danger 项，保留远场 reach 到 3m）
  A2_wo_unclamp    : disable_safety_clamp=False（回退单位化+clip 安全夹子）
  A8_tvs           : time_varying_scale=True（回退时变步长调度；补跑档，20260711 讨论点3 拍板新增，
                     使 schedule 因子获得单变量直接证据——此前仅有对照表整 operating point 间接证据）
  A3_wo_proj       : kinematic_projection=False（无任何运动学约束）
  A4_soft_kin      : kinematic_projection=False + lambda_kinematic=0.3（软罚替代硬投影）
  A5_wo_svo        : svo_weight=0（去 SVO 正则）
  A6_wo_lane       : lane_weight=0（去 lane 正则）
  A7_social_force  : svo_config=默认 SvoTorchConfig()（δ0=0.2，开 social force）
  B1-B4            : 敏感性第二批（20260711 任务3 拍板）：danger_score_weight 2/10、magnitude_cap 0.5/2.0。
                     非组件消融，不入 tab:ablation 主表；供正文敏感性一句/rebuttal 备用。

增量落盘：每档跑完立即写 parts/{name}.json；重跑自动跳过已完成档（续跑容错）；
最后合并 eval_v10_ablation.json。只读模型，不动生产脚本。GPU 由 CUDA_VISIBLE_DEVICES 指定。
"""
import json
import os
import sys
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
GNN = _REPO  # 兼容原脚本内的 GNN 引用
import eval_v9_svo as E  # noqa: E402
import eval_v10_threeway_closesubset as V  # noqa: E402

OUT = Path(C.EVAL_RESULTS_DIR) / 'v10_ablation_closesubset_chunk1'
PARTS = OUT / 'parts'
PARTS.mkdir(parents=True, exist_ok=True)

# 口径 = chunk1 canonical
N_CLOSE, GT_THRESH, MAX_LOAD, CHUNK, SEED_BASE = 150, 8.0, 1000, 1, 1000


def make_ablation_configs():
    """8 档：D 主档 dict 逐字取自 V.make_configs()，每档单变量修改。"""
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
        ('A7_social_force', dict(d_base, svo_config=E.SvoTorchConfig())),  # δ0=0.2 默认开
        # 敏感性第二批（B 档）
        ('B1_wd2', dict(d_base, danger_score_weight=2.0)),
        ('B2_wd10', dict(d_base, danger_score_weight=10.0)),
        ('B3_cap05', dict(d_base, magnitude_cap=0.5)),
        ('B4_cap2', dict(d_base, magnitude_cap=2.0)),
    ]


def np_clean(per):
    return [{k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
             for k, v in p.items()} for p in per]


def main():
    print(f'[ablation] checkpoint = {V.CKPT}')
    print(f'[ablation] N={N_CLOSE} gt_thresh<{GT_THRESH}m chunk={CHUNK} seed_base={SEED_BASE}')
    det_on = V.set_determinism(True)

    print('[1] 加载数据集（顺序扫描凑 close-subset）...', flush=True)
    ds = E.SimpleEvalDataset(V.PD, V.DP, max_samples=MAX_LOAD,
                             exclude_truncated=True, fix_agent_alignment=True)
    idxs, gt_min = V.select_close_subset(ds, GT_THRESH, N_CLOSE)
    print(f'[1] close-subset: {len(idxs)} 样本  GT_min mean={np.mean(gt_min):.2f}', flush=True)

    print('[2] 加载模型 + 预计算 condition (chunk=1 canonical)...', flush=True)
    gnn, cond_enc, diff, _head, lane_enc = E.load_models(V.CKPT, V.DEVICE, use_agent_xy=False)
    V._DIFF['model'] = diff
    danger_cfg = E.DangerScoreConfig()
    samples = V.precompute_samples(ds, idxs, gnn, cond_enc, lane_enc, CHUNK)
    print(f'[2] 预计算 {len(samples)} 样本完成', flush=True)

    print('[3] 8 档消融评估（每档 ~4-5min，增量落盘 parts/）...', flush=True)
    t0 = time.time()
    summaries, persample = [], {}
    for name, extra in make_ablation_configs():
        part = PARTS / f'{name}.json'
        if part.exists():
            payload = json.load(open(part))
            summaries.append(payload['summary'])
            persample[name] = payload['per']
            print(f'  [{name}] 已存在，跳过（续跑模式）', flush=True)
            continue
        tc = time.time()
        per = V.run_config(name, extra, samples, danger_cfg, SEED_BASE)
        s = V.summarize(name, per)
        per_c = np_clean(per)
        json.dump(dict(summary=s, per=per_c), open(part, 'w'), indent=1, ensure_ascii=False)
        summaries.append(s)
        persample[name] = per_c
        print(f'  [{name}] done  DANGER={s["danger_mean"]:.2f}±{s["danger_std"]:.2f}  '
              f'gg={s["gg_mean"]:.2f}  coll_gen={s["coll_genuine"]*100:.0f}%  '
              f'offr={s["offr_mean"]*100:.0f}%  accMx={s["ac_mx_mean"]:.3f}  '
              f'({time.time()-tc:.0f}s)', flush=True)
    seconds = time.time() - t0

    V.print_report(gt_min, summaries, seconds)

    payload = dict(
        meta=dict(n_close=len(samples), gt_thresh=GT_THRESH, seed_base=SEED_BASE,
                  deterministic=det_on, checkpoint=V.CKPT, k=V.COMMON['k'], chunk=CHUNK,
                  seed_near_m=V.SEED_NEAR_M, seed_min_frame=V.SEED_MIN_FRAME,
                  gt_min_mean=float(np.mean(gt_min)), seconds=seconds,
                  note='ablation of D_danger_s1_cap1_notvs, single-variable per arm'),
        summaries=summaries, persample=persample,
    )
    jp = OUT / 'eval_v10_ablation.json'
    json.dump(payload, open(jp, 'w'), indent=2, ensure_ascii=False)
    print(f'\n[saved] {jp}', flush=True)


if __name__ == '__main__':
    main()
