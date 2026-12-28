#!/usr/bin/env python3
""" Export Table IV  All data:Ref +  Five target tranches (including −30  Same in place. −22.5)× 3  Group Feed Base.

 Products(DIFFSVO_SVO_OUT, Default outputs/svo_controllability/):
  svo_per_scenario.csv          Scene by scene(3  Feed × 6  Arm. × 150  scene = 2700  Line, all of the cursor fields)
  svo_arm_summary_per_seed.csv   Seed-by-Aft Summary(18 Okay.)
  svo_full_data.md               Crossseed Sum, Relative Ref And the way things are going, the way things are going, the way things are going.- Response
  svo_full_data.json             Machine-readable version of all the above
 Data Sources:DIFFSVO_SVO_RUNS  Down seed{seed}/parts/*.npz.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

import os
import sys

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))
import config as C  # noqa: E402

# SVO  Reader directory for controlled experiments(diag_svo_guidance.py  Output)
ROOT = Path(os.environ.get('DIFFSVO_SVO_RUNS',
                           _REPO / 'results/table_iv'))
OUT = Path(os.environ.get('DIFFSVO_SVO_OUT', Path(C.OUTPUT_DIR) / 'svo_controllability'))
SEEDS = [1000, 2000, 3000]
TARGETS = [-30.0, -22.5, -15.0, -7.5, 0.0]
ARMS = ['base'] + TARGETS
DT = 0.1
ACC_CAP = 5.9          # Align with the figure:|a| ≥ 5.9 m/s²( Projection ceiling 6.0 It’s... 98%)

#  Fields of the plate that will be dropped directly by scene
SCALARS = ['alpha_hard_s1_ego_T', 'alpha_hard_s1_agent_T', 'alpha_hard_s5_ego_T', 'alpha_hard_s5_agent_T',
           'alpha_soft_ego_T', 'alpha_soft_agent_T', 'alpha_hard_ego_T', 'alpha_hard_agent_T',
           'ego_A0', 'ego_Y0', 'ego_n_yield', 'ego_n_aggr', 'agent_n_yield', 'agent_n_aggr',
           'outcome_danger', 'has_collision', 'min_center_dist',
           'offroad_frac_road', 'agent_offroad_frac_road',
           'ego_mean_speed', 'agent_mean_speed', 'ego_max_speed_mps', 'ego_max_acc_mps2',
           'ego_acc_exceed_frac', 'ego_path_m', 'agent_path_m', 'ego_v0_jump']


def cap_frac(dxdy):
    """| Speed up.| ≥ ACC_CAP ♪ The frame of the world ♪ 0→1 The frame sews, the sample by sample.."""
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
        d = ROOT / f'seed{s}' / 'parts'
        data[s] = {t: np.load(d / arm_file(t), allow_pickle=True) for t in ARMS}
    return data


def paired(a, b):
    """Scene-by-scenes: Medium difference, average difference, symbol test p,  Positive and negative counts."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    npos, nneg = int((diff > 0).sum()), int((diff < 0).sum())
    p = stats.binomtest(npos, npos + nneg).pvalue if npos + nneg else float('nan')
    return dict(median=float(np.median(diff)), mean=float(diff.mean()),
                pos=npos, neg=nneg, p=float(p))


def dose(data, seed, targets, key):
    """Dose in the sample- Response:spearman, OLS  Slope, bootstrap CI( New for each torrent base rng,Revertible)."""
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

    # ---------------- 1) Scene by scene CSV ----------------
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

    # ---------------- 2)  Seed-by-Aft Summary ----------------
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

    # ---------------- 3)  Relative Ref The statistics of the matchmaking system ----------------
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

    # ---------------- 4) Dose- Response (fifth tranche) /  Four-class two.)----------------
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

    md = [f'# SVO  Controllable experiments: all data(Ref +  Five target tranches × 3  Group Feed Base)', '',
          ' Data Sources:`seed{1000,2000,3000}/parts/*.npz`  ',
          f'n = {n}  Close interaction scenes; all arms and processes generated(`all_arms_same_process=True`),It’s a pair..  ',
          'α =  Hard and end frame, unsettled before counting(`alpha_hard_s1_*_T`); Positive= Cooperation, negative= Competition.  ',
          '**Ref =  Main File Settings**:In the reservation and the object SVO  Item(λ_svo = 0.2,  Relative Δα = 15°),But not with absolute targets, not with independent control.(s = 0).The five target slots are all... s = 0.5.  ',
          '**−22.5  File and −30 The file is identical.**( Three sets of seeds max|diff| = 0.000e+00), Reason is that the controller only recognizes the symbol of the target angle, does not recognize the deviation size; this is a complete list.',
          '', '##  Table 1　 Seed-by-Fix ×  Arms by Arms, read all.', '']
    hdr = ['seed', 'arm', 'ego α', 'key α', 'danger', 'danger  Middle', ' Collision %', ' Centre spacing Mean', ' Centre Distance Medium',
           'ego  Crossing the border %', 'key  Crossing the border %', 'ego  Top %', 'key  Top %', 'ego  Average speed', 'key  Average speed', 'ego  Maximum acceleration', ' Time used s']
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

    md += ['', '##  Table 2　 Sum of seeds across three groups (average) [ Min,  Max])', '']
    hdr2 = ['arm', 'ego α', 'key α', 'danger', ' Collision %', ' Centre Distance Medium', 'ego  Crossing the border %', 'key  Crossing the border %', 'ego  Top %', 'key  Top %']
    md += ['| ' + ' | '.join(hdr2) + ' |', '|' + '---|' * len(hdr2)]
    for t in ARMS:
        g = lambda k: [per_seed[s][arm_label(t)][k] for s in SEEDS]
        md.append('| ' + ' | '.join([arm_label(t), mr(g('alpha_hard_s1_ego_T')), mr(g('alpha_hard_s1_agent_T')),
                                     mr(g('outcome_danger')), mr(g('collision_pct'), 1),
                                     mr(g('min_center_dist_median')),
                                     mr([100 * v for v in g('offroad_frac_road')], 1),
                                     mr([100 * v for v in g('agent_offroad_frac_road')], 1),
                                     mr(g('ego_cap_pct'), 1), mr(g('agent_cap_pct'), 1)]) + ' |')

    md += ['', '##  Table 3　 Targets relative Ref ♪ And the scene-by-scenes statistics ♪', '',
           ' Each cell is「 Medium difference /  Average margin (positive): Negative, p)」,p  Mark. Top frame difference in percentage points.', '']
    hdr3 = ['seed', 'arm', 'Δego α', 'Δkey α', 'Δdanger', 'Δcollision', 'Δego  Top(pp)']
    md += ['| ' + ' | '.join(hdr3) + ' |', '|' + '---|' * len(hdr3)]
    for s in SEEDS:
        for t in TARGETS:
            v = vs_ref[s][arm_label(t)]
            cell = lambda d, nd=2: f"{d['median']:+.{nd}f} / {d['mean']:+.{nd}f} ({d['pos']}:{d['neg']}, p={d['p']:.2g})"
            md.append('| ' + ' | '.join([str(s), arm_label(t), cell(v['ego_alpha']), cell(v['key_alpha']),
                                         cell(v['danger']), cell(v['collision']), cell(v['ego_cap'], 1)]) + ' |')

    md += ['', '##  Table 4　Dose- Response (seed-by-seed-based; fifth tranche) =  Ham −22.5, Fourth. =  Remove the repetition. −22.5)', '']
    hdr4 = ['seed', ' caliber', ' Vehicles', 'spearman ρ', 'ρ>0  scene', 'OLS  Slope', ' Slope 95% CI', ' Middle slope', ' Slope>0 %']
    md += ['| ' + ' | '.join(hdr4) + ' |', '|' + '---|' * len(hdr4)]
    for s in SEEDS:
        for tag, lv in (('5levels', ' Five.'), ('4levels', ' Fourth.')):
            for who, wl in (('ego', 'ego'), ('key', 'key')):
                d = dr[s][f'{tag}_{who}']
                md.append('| ' + ' | '.join([str(s), lv, wl, f"{d['rho_mean']:+.3f}",
                    f"{d['rho_pos']}/{n}" + (f"({d['rho_nan']}  Undefined Constant scene)" if d['rho_nan'] else ''),
                    f"{d['slope_mean']:+.3f}", f"[{d['slope_ci'][0]:+.3f}, {d['slope_ci'][1]:+.3f}]",
                    f"{d['slope_median']:+.3f}", f"{d['slope_pos_pct']:.1f}"]) + ' |')

    md += ['', '##  Table 5　 Arms. α Sput average (relative figure) a)', '']
    md += ['|  Vehicles | seed | ' + ' | '.join(arm_label(t) for t in ARMS) + ' |', '|' + '---|' * (len(ARMS) + 2)]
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
