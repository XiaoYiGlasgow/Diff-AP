#!/usr/bin/env python3
"""Print Tables III, V, VI and VII from saved results. Runs in seconds without a GPU.

Usage:
    python scripts/print_tables.py          # archived results in results/
    python scripts/print_tables.py --own    # your own runs under DIFFSVO_RESULTS_DIR

Table IV has its own script: python scripts/make_table_target_alpha.py
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

_REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_REPO), str(_REPO / 'scripts')]
import config as C  # noqa: E402
import realism_jsd as J  # noqa: E402

ARCHIVE = _REPO / 'results'
OWN = Path(C.EVAL_RESULTS_DIR)
FILES = {
    'iii': (ARCHIVE / 'table_iii.json', OWN / 'v10_threeway_closesubset/eval_v10_threeway_closesubset.json'),
    'iii_npz': (ARCHIVE / 'table_iii_ego_trajectories.npz', OWN / 'v10_threeway_closesubset/ego_trajectories.npz'),
    'v': (ARCHIVE / 'table_v.json', OWN / 'v10_stratified/eval_v10_stratified.json'),
    'vi_npz': (ARCHIVE / 'table_vi_ego_trajectories.npz', OWN / 'v10_stratified/ego_trajectories.npz'),
    'vii': (ARCHIVE / 'table_vii.json', OWN / 'v10_ablation_closesubset_chunk1/eval_v10_ablation.json'),
}
ARM_NAMES = {
    'S_softmin_ref': 'Soft-min', 'C_closing_roles': 'Closing-corrected', 'D_danger_s1_cap1_notvs': 'Diff-AP',
    'A0_full': 'Full method', 'A1_wo_danger': 'w/o danger objective', 'A2_wo_unclamp': 'w/o unclamping',
    'A8_tvs': 'w/o constant schedule', 'A3_wo_proj': 'w/o kinematic projection',
    'A4_soft_kin': 'soft kinematic penalty', 'A5_wo_svo': 'w/o SVO regulariser',
    'A6_wo_lane': 'w/o lane regulariser', 'A7_social_force': 'with social force',
    'B1_wd2': 'danger weight 2', 'B2_wd10': 'danger weight 10', 'B3_cap05': 'magnitude cap 0.5',
    'B4_cap2': 'magnitude cap 2',
}
TYPE_NAMES = {'oncoming': 'Oncoming', 'same': 'Same-direction', 'agent_slow': 'Slow key agent', 'overall': 'Overall'}
PER_STEP_TO_MPS2 = 100.0     # displacement change per 0.1 s step -> m/s^2


def wilson(rate: float, n: int) -> str:
    z = 1.959963984540054
    centre = (rate + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f'[{100 * (centre - half):.0f}, {100 * (centre + half):.0f}]'


def source(meta: dict) -> str:
    return f"n = {meta.get('n_close', meta.get('n'))}, device = {meta['device']}"


def print_guidance_table(title: str, payload: dict, jsd: Optional[dict] = None) -> None:
    print(f'\n{title} ({source(payload["meta"])})')
    print(f'{"configuration":<26}{"danger":>14}{"median":>8}{"gap<8m %":>10}{"collision % [95% CI]":>22}'
          f'{"off-road %":>12}{"max acc":>9}' + (f'{"JSD speed":>11}{"acc":>8}{"heading":>9}' if jsd else ''))
    for s in payload['summaries']:
        line = (f'{ARM_NAMES.get(s["name"], s["name"]):<26}{s["danger_mean"]:>8.2f}±{s["danger_std"]:<5.2f}'
                f'{s["danger_median"]:>8.2f}{100 * s["gg_bands"]["<8.0m"]:>10.0f}'
                f'{100 * s["coll_genuine"]:>12.0f} {wilson(s["coll_genuine"], s["n"]):<9}'
                f'{100 * s["offr_mean"]:>12.1f}{PER_STEP_TO_MPS2 * s["ac_mx_mean"]:>9.1f}')
        if jsd:
            line += ''.join(f'{jsd["overall"]["jsd"][s["name"]][m]:>{w}.4f}' for m, w in zip(J.METRICS, (11, 8, 9)))
        print(line)


def print_stratified(payload: dict) -> None:
    print(f'\nTable V: danger by interaction type and initial gap ({source(payload["meta"])})')
    print(f'{"group":<20}{"n":>4}{"delta danger":>15}{"flip % [95% CI]":>20}{"danger":>9}{"recorded":>10}'
          f'{"gap mean (median)":>20}{"TTC":>7}{"PET":>7}{"severity":>10}')
    rows = [*payload['groups'].items(), *payload['per_class'].items(), ('overall', payload['overall'])]
    for name, s in rows:
        print(f'{name:<20}{s["n"]:>4}{s["delta_danger"]:>9.2f}±{s["delta_danger_ci"]:<5.2f}'
              f'{100 * s["coll"]:>10.0f} {wilson(s["coll"], s["n"]):<9}{s["danger"]:>9.2f}{s["gt_danger"]:>10.2f}'
              f'{s["gg"]:>11.2f} ({s["gg_median"]:>6.2f}){s["min_ttc"]:>7.2f}{s["pet"]:>7.2f}{s["severity"]:>10.2f}')


def print_realism(payload: dict, jsd: dict) -> None:
    print(f'\nTable VI: realism ({source(payload["meta"])})')
    print(f'{"type":<18}{"ego off-road %":>15}{"key off-road %":>16}{"max acc":>9}{"JSD speed":>11}{"acc":>8}{"heading":>9}')
    for name, s in [*payload['per_class'].items(), ('overall', payload['overall'])]:
        scores = next(iter(jsd[name]['jsd'].values()))
        print(f'{TYPE_NAMES[name]:<18}{100 * s["offr"]:>15.1f}{100 * s["ag_offr"]:>16.1f}'
              f'{PER_STEP_TO_MPS2 * s["ac_mx"]:>9.1f}{scores["speed"]:>11.4f}{scores["acceleration"]:>8.4f}'
              f'{scores["heading_change"]:>9.4f}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--own', action='store_true', help='read your own runs under DIFFSVO_RESULTS_DIR')
    own = parser.parse_args().own
    path = {key: pair[own] for key, pair in FILES.items()}
    load = lambda key: json.loads(path[key].read_text())  # noqa: E731
    found = False
    if path['iii'].exists():
        found = True
        print_guidance_table('Table III: guidance configurations', load('iii'), J.jsd_from_file(path['iii_npz']))
    if path['v'].exists():
        found = True
        stratified = load('v')
        print_stratified(stratified)
        print_realism(stratified, J.jsd_from_file(path['vi_npz']))
    if path['vii'].exists():
        found = True
        print_guidance_table('Table VII: guidance ablation and sensitivity', load('vii'))
    if not found:
        raise SystemExit(f'No results under {OWN}. Run the evaluation commands in docs/REPRODUCE.md first.')


if __name__ == '__main__':
    main()
