#!/usr/bin/env python3
"""SVO  Controllable Charts(2x2):Reference +  Objective −30 / −15 / −7.5 / 0.

−22.5  Arms and −30  Arms by arms.:smooth-L1 Yes. | Error| > 1°  Time gradient constant as sign,SVO  Gradients are a noise-stalking line.
The whole article ego+key  Unitize joint tracks, with target values updated only with symbols. −30.

 Panel:(a)  Generate α  By target dose- Response(ego  Solid / agent Fold lines, three seed bases);
      (b)  Hazard;(c)  Increase speed top frame ratio (mutual costs));(d) Slash-by-scenes distribution.
The error stick. =  Cross 150  Average of a scene 95% CI; Reference arm Ref  Single left one.).
 Fonts Prefer Times New Roman, Use when system is not installed matplotlib I brought it with me. STIX.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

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
TARGETS = [-30.0, -15.0, -7.5, 0.0]   # −22.5 with −30  Same one by one, only drawings −30
REF_X = -40.0
REF_JIT = {1000: -1.6, 2000: 0.0, 3000: 1.6}   # Ref  Line 3 seed groups are staggered horizontally, avoiding overlap                          # A single tic (without style control) for the reference arm, separated from the target slot by vertical wire
DT = 0.1
# Okabe–Ito  Colour colour: Coloral impairment is friendly and the turn-glaz can still be distinguished
COLORS = {1000: '#0072B2', 2000: '#D55E00', 3000: '#009E73'}
TNR_DIR = Path('/usr/share/fonts/truetype/msttcorefonts')


def setup_font():
    """ Registration Times New Roman; Use when system is not installed matplotlib I brought it with me. STIX."""
    for f in ('Times_New_Roman.ttf', 'Times_New_Roman_Bold.ttf',
              'Times_New_Roman_Italic.ttf', 'Times_New_Roman_Bold_Italic.ttf'):
        p = TNR_DIR / f
        if p.exists():
            fm.fontManager.addfont(str(p))
    names = {f.name for f in fm.fontManager.ttflist}
    font = 'Times New Roman' if 'Times New Roman' in names else 'STIXGeneral'
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': [font],
        #  Mathematical fonts are consistent with text (with Greek letters) α with ≥)
        'mathtext.fontset': 'custom', 'mathtext.rm': font,
        'mathtext.it': f'{font}:italic', 'mathtext.bf': f'{font}:bold',
        'mathtext.cal': font, 'mathtext.sf': font,
        'mathtext.tt': font, 'mathtext.default': 'it', 'font.size': 8,
        'axes.labelsize': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 7.2,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
        'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5, 'grid.color': '0.6',
        'axes.spines.top': False, 'axes.spines.right': False,
        'figure.dpi': 200, 'savefig.dpi': 600, 'savefig.bbox': 'tight',
        'pdf.fonttype': 42, 'ps.fonttype': 42,      #  Font Embedded As TrueType, Input system is scrutinised
    })


def cap_frac(dxdy):
    """| Speed up.| ≥ 5.9 m/s² ♪ The frame of the world ♪ 0→1 The frame sews, the sample by sample.."""
    sp = np.linalg.norm(dxdy, axis=-1) / DT
    acc = np.diff(sp, axis=1)[:, 1:] / DT
    return (np.abs(acc) >= 5.9).mean(1)


def mean_ci(v):
    v = np.asarray(v, float)
    return v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))


def load(seed):
    d = ROOT / f'seed{seed}' / 'parts'
    arms = {'base': np.load(d / 'base.npz', allow_pickle=True)}
    for t in TARGETS:
        arms[t] = np.load(d / f'st0.5_tg{t:+g}.npz', allow_pickle=True)
    return arms


def ref_axis(ax):
    """- Put it on. x Axis set [Ref | −30 −15 0], Single reference arm, avoiding cross-pointing to represent reference level."""
    ax.axvline(-35.0, color='0.75', lw=0.7, ls='-', zorder=1)
    ax.set_xlim(-45, 5)
    ax.set_xticks([REF_X] + TARGETS)
    ax.set_xticklabels(['Ref'] + [('0' if v == 0 else f'\u2212{abs(v):g}') for v in TARGETS])
    ax.tick_params(axis='x', labelsize=6.8)            #  Five-set labels are more secure.,x  Turn the axis in small.


def panel_letter(ax, s):
    ax.text(-0.19, 1.06, s, transform=ax.transAxes, fontweight='bold', fontsize=9, va='bottom')


def main():
    setup_font()
    OUT.mkdir(parents=True, exist_ok=True)
    data = {s: load(s) for s in SEEDS}
    x = np.asarray(TARGETS, float)

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.55))

    # ---------- (a) Dose- Response ----------
    ax = axes[0, 0]
    for s in SEEDS:
        for who, ls, mk, mfc in (('ego', '-', 'o', None), ('agent', '--', 's', 'white')):
            key = f'alpha_hard_s1_{who}_T'
            ms, hs = zip(*[mean_ci(data[s][t][key]) for t in TARGETS])
            ax.errorbar(x, ms, yerr=hs, ls=ls, marker=mk, ms=3.2, mew=0.8, capsize=1.8,
                        elinewidth=0.8, lw=1.2, color=COLORS[s],
                        mfc=COLORS[s] if mfc is None else mfc, zorder=3)
            rm, rh = mean_ci(data[s]['base'][key])          #  Reference arm:ego with key I’ll draw them all.
            ax.errorbar([REF_X + REF_JIT[s]], [rm], yerr=[rh], ls='none', marker=mk, ms=3.2, mew=0.8,
                        capsize=1.8, elinewidth=0.8, color=COLORS[s],
                        mfc=COLORS[s] if mfc is None else mfc, zorder=3)
    ax.set_xlabel(r'Target SVO $\alpha^{*}$ (deg)')
    ax.set_ylabel('Generated SVO (deg)\n' + r'($+$ cooperative / $-$ competitive)')
    ax.set_title('Dose–response')
    ref_axis(ax); panel_letter(ax, '(a)')

    # ---------- (b)  Hazard ----------
    ax = axes[0, 1]
    for s in SEEDS:
        ms, hs = zip(*[mean_ci(data[s][t]['outcome_danger']) for t in TARGETS])
        ax.errorbar(x, ms, yerr=hs, marker='D', ms=2.8, capsize=1.8, elinewidth=0.8, lw=1.2,
                    color=COLORS[s], zorder=3)
        rm, rh = mean_ci(data[s]['base']['outcome_danger'])
        ax.errorbar([REF_X + REF_JIT[s]], [rm], yerr=[rh], ls='none', marker='D', ms=2.8, capsize=1.8,
                    elinewidth=0.8, color=COLORS[s], zorder=3)
    ax.set_xlabel(r'Target SVO $\alpha^{*}$ (deg)')
    ax.set_ylabel('Outcome danger score')
    ax.set_title('Danger level')
    ref_axis(ax); panel_letter(ax, '(b)')

    # ---------- (c)  Sports costs. ----------
    ax = axes[1, 0]
    for s in SEEDS:
        for who, ls, mk, mfc in (('ego', '-', 'o', None), ('agent', '--', 's', 'white')):
            vm, vh = zip(*[mean_ci(100 * cap_frac(data[s][t][f'{who}_dxdy'])) for t in TARGETS])
            ax.errorbar(x, vm, yerr=vh, ls=ls, marker=mk, ms=3.2, mew=0.8, capsize=1.8,
                        elinewidth=0.8, lw=1.2, color=COLORS[s],
                        mfc=COLORS[s] if mfc is None else mfc, zorder=3)
            rm, rh = mean_ci(100 * cap_frac(data[s]['base'][f'{who}_dxdy']))
            ax.errorbar([REF_X + REF_JIT[s]], [rm], yerr=[rh], ls='none', marker=mk, ms=3.2, mew=0.8,
                        capsize=1.8, elinewidth=0.8, color=COLORS[s],
                        mfc=COLORS[s] if mfc is None else mfc, zorder=3)
    ax.set_xlabel(r'Target SVO $\alpha^{*}$ (deg)')
    ax.set_ylabel(r'Frames at $|a|\geq5.9$ m/s$^{2}$ (%)')
    ax.set_title('Kinematic cost')
    ref_axis(ax); panel_letter(ax, '(c)')

    # ---------- (d) Slash-by-scenes distribution ----------
    ax = axes[1, 1]
    slopes = {s: np.array([np.polyfit(x, y, 1)[0]
                           for y in np.stack([data[s][t]['alpha_hard_s1_ego_T'] for t in TARGETS], 1)])
              for s in SEEDS}
    #  Three curves share a sub-box, and 0  Right on the box border.(k*0.2), Otherwise, cross. 0 The box will mix the top and the bottom.
    allv = np.concatenate(list(slopes.values()))
    k0, k1 = int(np.floor(allv.min() / 0.2)), int(np.ceil(allv.max() / 0.2))
    edges = np.arange(k0, k1 + 1) * 0.2
    for s in SEEDS:
        sl = slopes[s]
        ax.hist(sl, bins=edges, histtype='step', lw=1.2, color=COLORS[s],
                label=f'median {np.median(sl):+.2f}, {100 * (sl > 0).mean():.0f}% positive')
    ax.axvline(0, color='0.25', lw=0.8, ymax=0.62)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.38)        #  Leave the legend clean.
    ax.set_xlabel('Per-scenario slope (deg generated / deg target)')
    ax.set_ylabel('Number of scenarios')
    ax.set_title('Ego dose–response slope (OLS over the four levels)')
    ax.legend(fontsize=6.6, loc='upper left', borderaxespad=0.3, handlelength=1.6,
              frameon=True, framealpha=1.0, facecolor='white', edgecolor='none')
    panel_letter(ax, '(d)')

    # ----------  Common Legend (Colour= Seed base, line type/ Tags= Vehicles;Broar=Scene hazard level) ----------
    #  Order by matplotlib ..the column is filled first: 1~2  Set three groups of seeds, 3  Put two cars in the line, no. 4  Linear Ref  Annotations
    handles = [Line2D([], [], color=COLORS[s], lw=1.2, label=f'Seed base {s}') for s in SEEDS]
    handles += [Line2D([], [], color='none', label=' ')]
    handles += [Line2D([], [], color='0.25', lw=1.2, ls='-', marker='o', ms=3.2, label='Ego agent'),
                Line2D([], [], color='0.25', lw=1.2, ls='--', marker='s', ms=3.2, mfc='white',
                       label='Key agent'),
                Line2D([], [], color='0.25', lw=1.2, ls='-', marker='D', ms=2.8,
                       label='Scenario danger, panel (b)'),
                Line2D([], [], color='none', label='Ref: headline setting, no target command')]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, -0.055),
               ncol=4, frameon=False, handlelength=2.2, columnspacing=1.6, handletextpad=0.6)

    fig.tight_layout(w_pad=1.8, h_pad=1.6)
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'svo_controllability_2x2.{ext}')
    plt.close(fig)
    for f in sorted(OUT.glob('svo_controllability_2x2.*')):
        print(' ', f, f.stat().st_size)


if __name__ == '__main__':
    main()
