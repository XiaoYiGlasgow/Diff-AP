#!/usr/bin/env python3
"""导出 SVO 可控性实验的**全部**数据：Ref + 五个目标档（含与 −30 逐位相同的 −22.5）× 3 组种子基。

产物（docs/.../SVO作用研究_20260916-18/tables_20260928_full_5levels/）：
  svo_per_scenario.csv        逐场景明细（3 种子 × 6 臂 × 150 场景 = 2700 行，全部标量字段）
  svo_arm_summary_per_seed.*  逐种子逐臂汇总（18 行）
  svo_arm_summary_pooled.md   跨种子汇总（均值 [最小, 最大]）
  svo_paired_vs_ref.md        各臂相对 Ref 的逐场景配对统计（中位差/均值差/符号检验 p）
  svo_dose_response.md        剂量-响应（五档与四档两种口径，逐种子）
  svo_full_data.json          上述全部内容的机器可读版
数据源：eval_results/v10_svo_guidance_fix_20260916/main5_s{seed}_as1_st0.5/parts/*.npz（2026-09-27 那一轮）。
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

import os

_REPO = Path(__file__).resolve().parents[1]
# SVO 可控性实验的读数目录（diag_svo_guidance.py 的输出）
ROOT = Path(os.environ.get('DIFFSVO_SVO_RUNS',
                           _REPO / 'eval_results/v10_svo_guidance_fix_20260916'))
OUT = Path(os.environ.get('DIFFSVO_SVO_OUT', _REPO / 'outputs/svo_controllability'))
SEEDS = [1000, 2000, 3000]
TARGETS = [-30.0, -22.5, -15.0, -7.5, 0.0]
ARMS = ['base'] + TARGETS
DT = 0.1
ACC_CAP = 5.9          # 与出图一致：|a| ≥ 5.9 m/s²（投影上限 6.0 的 98%）

# 逐场景直接落盘的标量字段
SCALARS = ['alpha_hard_s1_ego_T', 'alpha_hard_s1_agent_T', 'alpha_hard_s5_ego_T', 'alpha_hard_s5_agent_T',
           'alpha_soft_ego_T', 'alpha_soft_agent_T', 'alpha_hard_ego_T', 'alpha_hard_agent_T',
           'ego_A0', 'ego_Y0', 'ego_n_yield', 'ego_n_aggr', 'agent_n_yield', 'agent_n_aggr',
           'outcome_danger', 'has_collision', 'min_center_dist',
           'offroad_frac_road', 'agent_offroad_frac_road',
           'ego_mean_speed', 'agent_mean_speed', 'ego_max_speed_mps', 'ego_max_acc_mps2',
           'ego_acc_exceed_frac', 'ego_path_m', 'agent_path_m', 'ego_v0_jump']


def cap_frac(dxdy):
    """|加速度| ≥ ACC_CAP 的帧占比（去掉第 0→1 帧接缝），逐样本。"""
    sp = np.linalg.norm(dxdy, axis=-1) / DT
    acc = np.diff(sp, axis=1)[:, 1:] / DT
    return (np.abs(acc) >= ACC_CAP).mean(1)


def arm_file(t):
    return 'base.npz' if t == 'base' else f'st0.5_tg{t:+g}.npz'


def arm_label(t):
    return 'Ref' if t == 'base' else ('0' if t == 0 else f'{t:g}')


def load():
    data = {}
    for s in SEEDS:
        d = ROOT / f'main5_s{s}_as1_st0.5' / 'parts'
        data[s] = {t: np.load(d / arm_file(t), allow_pickle=True) for t in ARMS}
    return data


def paired(a, b):
    """逐场景配对：中位差、均值差、符号检验 p、正负计数。"""
    diff = np.asarray(a, float) - np.asarray(b, float)
    npos, nneg = int((diff > 0).sum()), int((diff < 0).sum())
    p = stats.binomtest(npos, npos + nneg).pvalue if npos + nneg else float('nan')
    return dict(median=float(np.median(diff)), mean=float(diff.mean()),
                pos=npos, neg=nneg, p=float(p))


def dose(data, seed, targets, key):
    """样本内剂量-响应：spearman、OLS 斜率、bootstrap CI（每个种子基各自新建 rng，可复现）。"""
    x = np.asarray(targets, float)
    Y = np.stack([data[seed][t][key] for t in targets], 1)
    rho = np.array([stats.spearmanr(x, y)[0] if np.ptp(y) > 0 else np.nan for y in Y])
    sl = np.array([np.polyfit(x, y, 1)[0] for y in Y])
    rng = np.random.default_rng(0)
    boot = np.array([sl[rng.integers(0, len(sl), len(sl))].mean() for _ in range(5000)])
    return dict(rho_mean=float(np.nanmean(rho)), rho_pos=int((rho > 0).sum()),
                rho_nan=int(np.isnan(rho).sum()),
                slope_mean=float(sl.mean()), slope_median=float(np.median(sl)),
                slope_ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                slope_pos_pct=float(100 * (sl > 0).mean()),
                level_means=[float(data[seed][t][key].mean()) for t in targets])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    n = len(data[SEEDS[0]]['base']['outcome_danger'])

    # ---------------- 1) 逐场景明细 CSV ----------------
    cols = ['seed_base', 'arm', 'target_deg', 'scenario_index'] + SCALARS + ['ego_cap_frac', 'agent_cap_frac']
    with open(OUT / 'svo_per_scenario.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for s in SEEDS:
            for t in ARMS:
                z = data[s][t]
                ec, ac = cap_frac(z['ego_dxdy']), cap_frac(z['agent_dxdy'])
                for i in range(n):
                    w.writerow([s, arm_label(t), '' if t == 'base' else f'{t:g}', i]
                               + [f'{float(z[k][i]):.6g}' for k in SCALARS]
                               + [f'{ec[i]:.6g}', f'{ac[i]:.6g}'])

    # ---------------- 2) 逐种子逐臂汇总 ----------------
    metrics = ['alpha_hard_s1_ego_T', 'alpha_hard_s1_agent_T', 'outcome_danger', 'has_collision',
               'min_center_dist', 'offroad_frac_road', 'agent_offroad_frac_road',
               'ego_mean_speed', 'agent_mean_speed', 'ego_max_acc_mps2']
    per_seed = {}
    for s in SEEDS:
        per_seed[s] = {}
        for t in ARMS:
            z = data[s][t]
            row = {k: float(z[k].mean()) for k in metrics}
            row['danger_median'] = float(np.median(z['outcome_danger']))
            row['min_center_dist_median'] = float(np.median(z['min_center_dist']))
            row['collision_pct'] = 100 * float(z['has_collision'].mean())
            row['ego_cap_pct'] = 100 * float(cap_frac(z['ego_dxdy']).mean())
            row['agent_cap_pct'] = 100 * float(cap_frac(z['agent_dxdy']).mean())
            row['seconds'] = float(z['seconds'])
            per_seed[s][arm_label(t)] = row

    with open(OUT / 'svo_arm_summary_per_seed.csv', 'w', newline='') as f:
        keys = list(next(iter(per_seed[SEEDS[0]].values())).keys())
        w = csv.writer(f); w.writerow(['seed_base', 'arm'] + keys)
        for s in SEEDS:
            for t in ARMS:
                r = per_seed[s][arm_label(t)]
                w.writerow([s, arm_label(t)] + [f'{r[k]:.6g}' for k in keys])

    # ---------------- 3) 相对 Ref 的配对统计 ----------------
    paired_keys = {'ego_alpha': 'alpha_hard_s1_ego_T', 'key_alpha': 'alpha_hard_s1_agent_T',
                   'danger': 'outcome_danger', 'collision': 'has_collision'}
    vs_ref = {s: {} for s in SEEDS}
    for s in SEEDS:
        for t in TARGETS:
            vs_ref[s][arm_label(t)] = {lab: paired(data[s][t][k], data[s]['base'][k])
                                       for lab, k in paired_keys.items()}
            ec = cap_frac(data[s][t]['ego_dxdy']) - cap_frac(data[s]['base']['ego_dxdy'])
            vs_ref[s][arm_label(t)]['ego_cap'] = dict(median=float(100 * np.median(ec)),
                                                      mean=float(100 * ec.mean()),
                                                      pos=int((ec > 0).sum()), neg=int((ec < 0).sum()),
                                                      p=float(stats.binomtest(int((ec > 0).sum()),
                                                                              int((ec != 0).sum())).pvalue))

    # ---------------- 4) 剂量-响应（五档 / 四档两种口径）----------------
    dr = {}
    for s in SEEDS:
        dr[s] = {
            '5levels_ego': dose(data, s, TARGETS, 'alpha_hard_s1_ego_T'),
            '5levels_key': dose(data, s, TARGETS, 'alpha_hard_s1_agent_T'),
            '4levels_ego': dose(data, s, [-30.0, -15.0, -7.5, 0.0], 'alpha_hard_s1_ego_T'),
            '4levels_key': dose(data, s, [-30.0, -15.0, -7.5, 0.0], 'alpha_hard_s1_agent_T'),
        }

    # ---------------- 5) markdown ----------------
    def mr(vals, nd=2):
        v = np.asarray(vals, float)
        return f'{v.mean():.{nd}f} [{v.min():.{nd}f}, {v.max():.{nd}f}]'

    md = [f'# SVO 可控性实验：全部数据（Ref + 五个目标档 × 3 组种子基）', '',
          f'数据源：`eval_results/v10_svo_guidance_fix_20260916/main5_s{{1000,2000,3000}}_as1_st0.5/parts/*.npz`（2026-09-27 那一轮）  ',
          f'n = {n} 个近距离交互场景；所有臂同进程生成（`all_arms_same_process=True`），逐场景可配对。  ',
          'α = 硬累加末帧、计数前不平滑（`alpha_hard_s1_*_T`）；正=合作、负=竞争。  ',
          '**Ref = 主档设置**：保留求和目标里的 SVO 项（λ_svo = 0.2、相对 Δα = 15°），但不下绝对目标、不施加独立控制步（s = 0）。五个目标档均为 s = 0.5。  ',
          '**−22.5 档与 −30 档逐位完全相同**（三组种子 max|diff| = 0.000e+00），原因是控制器只认目标角的符号、不认偏差大小；此处完整列出。',
          '', '## 表 1　逐种子基 × 逐臂 全读数', '']
    hdr = ['seed', 'arm', 'ego α', 'key α', 'danger', 'danger 中位', '碰撞 %', '中心距 均值', '中心距 中位',
           'ego 越界 %', 'key 越界 %', 'ego 顶格 %', 'key 顶格 %', 'ego 均速', 'key 均速', 'ego 最大加速度', '用时 s']
    md += ['| ' + ' | '.join(hdr) + ' |', '|' + '---|' * len(hdr)]
    for s in SEEDS:
        for t in ARMS:
            r = per_seed[s][arm_label(t)]
            md.append('| ' + ' | '.join([str(s), arm_label(t),
                f"{r['alpha_hard_s1_ego_T']:.2f}", f"{r['alpha_hard_s1_agent_T']:.2f}",
                f"{r['outcome_danger']:.2f}", f"{r['danger_median']:.2f}", f"{r['collision_pct']:.1f}",
                f"{r['min_center_dist']:.2f}", f"{r['min_center_dist_median']:.2f}",
                f"{100 * r['offroad_frac_road']:.1f}", f"{100 * r['agent_offroad_frac_road']:.1f}",
                f"{r['ego_cap_pct']:.1f}", f"{r['agent_cap_pct']:.1f}",
                f"{r['ego_mean_speed']:.2f}", f"{r['agent_mean_speed']:.2f}",
                f"{r['ego_max_acc_mps2']:.2f}", f"{r['seconds']:.0f}"]) + ' |')

    md += ['', '## 表 2　跨三组种子汇总（均值 [最小, 最大]）', '']
    hdr2 = ['arm', 'ego α', 'key α', 'danger', '碰撞 %', '中心距 中位', 'ego 越界 %', 'key 越界 %', 'ego 顶格 %', 'key 顶格 %']
    md += ['| ' + ' | '.join(hdr2) + ' |', '|' + '---|' * len(hdr2)]
    for t in ARMS:
        g = lambda k: [per_seed[s][arm_label(t)][k] for s in SEEDS]
        md.append('| ' + ' | '.join([arm_label(t), mr(g('alpha_hard_s1_ego_T')), mr(g('alpha_hard_s1_agent_T')),
                                     mr(g('outcome_danger')), mr(g('collision_pct'), 1),
                                     mr(g('min_center_dist_median')),
                                     mr([100 * v for v in g('offroad_frac_road')], 1),
                                     mr([100 * v for v in g('agent_offroad_frac_road')], 1),
                                     mr(g('ego_cap_pct'), 1), mr(g('agent_cap_pct'), 1)]) + ' |')

    md += ['', '## 表 3　各目标档相对 Ref 的逐场景配对统计', '',
           '每格为「中位差 / 均值差（正:负, p）」，p 为符号检验。顶格帧差以百分点计。', '']
    hdr3 = ['seed', 'arm', 'Δego α', 'Δkey α', 'Δdanger', 'Δcollision', 'Δego 顶格(pp)']
    md += ['| ' + ' | '.join(hdr3) + ' |', '|' + '---|' * len(hdr3)]
    for s in SEEDS:
        for t in TARGETS:
            v = vs_ref[s][arm_label(t)]
            cell = lambda d, nd=2: f"{d['median']:+.{nd}f} / {d['mean']:+.{nd}f} ({d['pos']}:{d['neg']}, p={d['p']:.2g})"
            md.append('| ' + ' | '.join([str(s), arm_label(t), cell(v['ego_alpha']), cell(v['key_alpha']),
                                         cell(v['danger']), cell(v['collision']), cell(v['ego_cap'], 1)]) + ' |')

    md += ['', '## 表 4　剂量-响应（逐种子基；五档 = 含 −22.5，四档 = 去掉重复的 −22.5）', '']
    hdr4 = ['seed', '口径', '车辆', 'spearman ρ', 'ρ>0 场景', 'OLS 斜率', '斜率 95% CI', '斜率中位', '斜率>0 %']
    md += ['| ' + ' | '.join(hdr4) + ' |', '|' + '---|' * len(hdr4)]
    for s in SEEDS:
        for tag, lv in (('5levels', '五档'), ('4levels', '四档')):
            for who, wl in (('ego', 'ego'), ('key', 'key')):
                d = dr[s][f'{tag}_{who}']
                md.append('| ' + ' | '.join([str(s), lv, wl, f"{d['rho_mean']:+.3f}",
                    f"{d['rho_pos']}/{n}" + (f"（{d['rho_nan']} 个常数场景无定义）" if d['rho_nan'] else ''),
                    f"{d['slope_mean']:+.3f}", f"[{d['slope_ci'][0]:+.3f}, {d['slope_ci'][1]:+.3f}]",
                    f"{d['slope_median']:+.3f}", f"{d['slope_pos_pct']:.1f}"]) + ' |')

    md += ['', '## 表 5　各臂 α 的档位均值（对应图 a）', '']
    md += ['| 车辆 | seed | ' + ' | '.join(arm_label(t) for t in ARMS) + ' |', '|' + '---|' * (len(ARMS) + 2)]
    for who, key in (('ego', 'alpha_hard_s1_ego_T'), ('key', 'alpha_hard_s1_agent_T')):
        for s in SEEDS:
            md.append(f'| {who} | {s} | ' + ' | '.join(f'{data[s][t][key].mean():+.2f}' for t in ARMS) + ' |')
    md.append('')
    (OUT / 'svo_full_data.md').write_text('\n'.join(md), encoding='utf-8')

    json.dump(dict(meta=dict(n=n, seeds=SEEDS, targets=TARGETS, source=str(ROOT), acc_cap=ACC_CAP,
                             note='Ref = headline setting (lambda_svo=0.2, relative 15 deg, s=0); '
                                  'targets use s=0.5; -22.5 arm is bit-identical to -30'),
                   per_seed=per_seed, vs_ref=vs_ref, dose_response=dr),
              open(OUT / 'svo_full_data.json', 'w'), indent=1, ensure_ascii=False)
    for f in sorted(OUT.iterdir()):
        print(' ', f, f'({f.stat().st_size / 1024:.0f} KB)')


if __name__ == '__main__':
    main()
