#!/usr/bin/env python3
""" Out「Effect of target alpha* on ego--key behaviour and danger」 Table(Table IV,Ref +  Five.).

 One for each caliber.:
  A. median [95% CI]      ——  First average three groups of seeds by scene (three repeats of noise from the same scene)),
                              Again. 150  Median on a scene /  Mean, square brackets for scenes bootstrap It’s... 95% CI(n=150).
  B. mean [min, max]      —— The three seed basees are averaged after each of the three groups is equal [ Min,  Max].
 Both editions share the same column:alpha_0 / ΔEgo / alpha_s / ΔKey / Danger / ΔDanger / Collision (%) / Cap frames (%).
Δ  Matching of scene-by-scenes (average pairing of seeds first)),p is the symbol test;A  Version p Yes. 150 It’s a scenario.,B  Edit the most conservative of the three sets of seeds.
"""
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
ROWS = [0.0, -7.5, -15.0, -22.5, -30.0]          #  Layout: From 0  Down line.
DT = 0.1
NBOOT = 5000


def cap_frac(dxdy):
    sp = np.linalg.norm(dxdy, axis=-1) / DT
    acc = np.diff(sp, axis=1)[:, 1:] / DT
    return (np.abs(acc) >= 5.9).mean(1)


def load():
    d = {}
    for s in SEEDS:
        base = ROOT / f'seed{s}' / 'parts'
        d[s] = {'base': np.load(base / 'base.npz', allow_pickle=True)}
        for t in ROWS:
            d[s][t] = np.load(base / f'st0.5_tg{t:+g}.npz', allow_pickle=True)
    return d


def field(data, arm, name):
    """ Area by scene: direct in-seed, cross-seed average (three noises from same scene))."""
    if name == 'ego_cap':
        return np.mean([100 * cap_frac(data[s][arm]['ego_dxdy']) for s in SEEDS], axis=0)
    if name == 'key_cap':
        return np.mean([100 * cap_frac(data[s][arm]['agent_dxdy']) for s in SEEDS], axis=0)
    key = {'ego_alpha': 'alpha_hard_s1_ego_T', 'key_alpha': 'alpha_hard_s1_agent_T',
           'danger': 'outcome_danger', 'coll': 'has_collision'}[name]
    v = np.mean([data[s][arm][key] for s in SEEDS], axis=0)
    return 100 * v if name == 'coll' else v


def boot_ci(v, fn, rng):
    idx = rng.integers(0, len(v), (NBOOT, len(v)))
    b = np.array([fn(v[i]) for i in idx])
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def cell(v, nd, use_median, rng):
    fn = np.median if use_median else np.mean
    lo, hi = boot_ci(np.asarray(v, float), fn, rng)
    return f'${fn(v):.{nd}f}[{lo:.{nd}f},{hi:.{nd}f}]$'


def pfmt(p):
    if p < 1e-4:
        return f'<10^{{{int(np.floor(np.log10(p))) + 1}}}'
    return f'{p:.3f}' if p >= 1e-3 else f'{p:.1e}'


def variant_a(data):
    """median [95% CI]( Average seed before scene by scene)."""
    rng = np.random.default_rng(0)
    rows = []
    for arm in ['base'] + ROWS:
        lab = 'Reference' if arm == 'base' else f'${arm:g}^\\circ$'
        c = {k: field(data, arm, k) for k in ('ego_alpha', 'key_alpha', 'danger', 'coll', 'ego_cap')}
        out = [lab, cell(c['ego_alpha'], 1, True, rng)]
        for nm, src, nd in (('ego', 'ego_alpha', 1), ('key', 'key_alpha', 1)):
            pass
        if arm == 'base':
            out += ['--', cell(c['key_alpha'], 1, True, rng), '--',
                    cell(c['danger'], 2, True, rng), '--']
        else:
            d_ego = c['ego_alpha'] - field(data, 'base', 'ego_alpha')
            d_key = c['key_alpha'] - field(data, 'base', 'key_alpha')
            d_dan = c['danger'] - field(data, 'base', 'danger')
            def dc(d, nd):
                lo, hi = boot_ci(d, np.median, rng)
                p = stats.binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue
                return f'${np.median(d):+.{nd}f}\\,({pfmt(p)})$'
            out = [lab, cell(c['ego_alpha'], 1, True, rng), dc(d_ego, 1),
                   cell(c['key_alpha'], 1, True, rng), dc(d_key, 1),
                   cell(c['danger'], 2, True, rng), dc(d_dan, 2)]
        out += [cell(c['coll'], 1, False, rng), cell(c['ego_cap'], 1, False, rng)]
        rows.append(out)
    return rows


def variant_b(data):
    """mean [min, max]( Three seed base sets);Δ It’s... p  Take the most conservative of the three groups."""
    rows = []
    for arm in ['base'] + ROWS:
        lab = 'Reference' if arm == 'base' else f'${arm:g}^\\circ$'
        def mr(name, nd):
            per = []
            for s in SEEDS:
                if name == 'ego_cap':
                    per.append(100 * cap_frac(data[s][arm]['ego_dxdy']).mean())
                else:
                    k = {'ego_alpha': 'alpha_hard_s1_ego_T', 'key_alpha': 'alpha_hard_s1_agent_T',
                         'danger': 'outcome_danger', 'coll': 'has_collision'}[name]
                    v = data[s][arm][k].mean()
                    per.append(100 * v if name == 'coll' else v)
            per = np.array(per)
            return f'${per.mean():.{nd}f}[{per.min():.{nd}f},{per.max():.{nd}f}]$'
        if arm == 'base':
            out = [lab, mr('ego_alpha', 1), '--', mr('key_alpha', 1), '--', mr('danger', 2), '--']
        else:
            def dcell(key, nd):
                meds, ps = [], []
                for s in SEEDS:
                    d = data[s][arm][key] - data[s]['base'][key]
                    meds.append(np.median(d))
                    ps.append(stats.binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue)
                p = max(ps) if key != 'outcome_danger' else min(ps)
                return f'${np.mean(meds):+.{nd}f}\\,({pfmt(p)})$'
            out = [lab, mr('ego_alpha', 1), dcell('alpha_hard_s1_ego_T', 1),
                   mr('key_alpha', 1), dcell('alpha_hard_s1_agent_T', 1),
                   mr('danger', 2), dcell('outcome_danger', 2)]
        out += [mr('coll', 1), mr('ego_cap', 1)]
        rows.append(out)
    return rows


HEAD = (r'\textbf{$\alpha^{*}$} & \textbf{$\alpha_0$} & \textbf{$\Delta$Ego} & \textbf{$\alpha_s$} & '
        r'\textbf{$\Delta$Key} & \textbf{Danger} & \textbf{$\Delta$Danger} & \textbf{Collision (\%)} & '
        r'\textbf{Cap frames (\%)} \\')


def emit(rows, caption, label):
    out = [r'\begin{table*}[t]', r'\caption{' + caption + '}', r'\label{' + label + '}',
           r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{1.6pt}',
           r'\begin{tabular}{l r l r l r l r r}', r'\toprule', HEAD, r'\midrule']
    for i, r in enumerate(rows):
        out.append(' & '.join(r) + r' \\')
        if i == 0:
            out.append(r'\midrule')
    out += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    return '\n'.join(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    cap_a = (r'Effect of the target SVO $\alpha^{*}$ on ego--key behaviour and danger. '
             r'For every scenario the three random-seed bases are averaged first; $\alpha_0$, $\alpha_s$ and the danger '
             r'score are then reported as the median over the 150 scenarios and the collision rate and cap-frame '
             r'proportion as the mean, with bootstrap 95\% confidence intervals over scenarios in brackets. '
             r'$\Delta$ values are within-scenario paired differences with respect to the reference configuration, '
             r'with an exact sign test; the value in parentheses is that $p$. The reference keeps the summed SVO term ($\lambda_{\mathrm{svo}}=0.2$, relative '
             r'offset $\Delta\alpha=15^{\circ}$) but issues no absolute target ($s=0$); all commanded rows use $s=0.5$. '
             r'Cap frames are ego frames within 2\% of the $6$\,m/s$^{2}$ projection limit. Angles are in degrees.')
    cap_b = (r'Effect of the target SVO $\alpha^{*}$ on ego--key behaviour and danger. Each cell is the mean over three '
             r'random-seed bases with the across-seed range in brackets. $\Delta$ values are within-scenario paired '
             r'median differences with respect to the reference configuration; the reported $p$ is the most conservative '
             r'of the three seed bases (largest for the SVO shifts, smallest for the danger difference); the value in 'r'parentheses is that $p$. The reference '
             r'keeps the summed SVO term ($\lambda_{\mathrm{svo}}=0.2$, relative offset $\Delta\alpha=15^{\circ}$) but '
             r'issues no absolute target ($s=0$); all commanded rows use $s=0.5$. Cap frames are ego frames within 2\% '
             r'of the $6$\,m/s$^{2}$ projection limit. Angles are in degrees.')
    a = emit(variant_a(data), cap_a, 'tab:target_alpha')
    b = emit(variant_b(data), cap_b, 'tab:target_alpha')
    (OUT / 'table_target_alpha_A_median_ci.tex').write_text(a + '\n')
    (OUT / 'table_target_alpha_B_mean_range.tex').write_text(b + '\n')
    print(a, '\n\n', b)


if __name__ == '__main__':
    main()
