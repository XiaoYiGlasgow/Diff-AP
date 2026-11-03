#!/usr/bin/env python3
"""SVO 可控性图（投稿版，2x2 单张）：Reference + 目标 −30 / −15 / −7.5 / 0（main5 那一轮的数据）。

由 plot_svo_controllability_20260927_4levels.py 派生：读数、配色、字体、口径完全一致，只把三联图 + 独立斜率直方图
合并成一张双栏 2x2（(a) 剂量-响应 / (b) 危险度 / (c) 运动学代价 / (d) 逐场景斜率分布），供版面二选一。

−22.5 臂与 −30 臂逐位相同（smooth_l1 在 |误差|>1° 时梯度恒为 sign，g_svo 又逐帧单位化 ⇒ 目标值只以符号参与更新），
故不入图。

三块：(a) 生成 α 随目标的剂量-响应（ego 实线 / agent 虚线，三组种子基）；
      (b) 危险度；(c) 加速度顶格帧占比（运动学代价）。
误差棒 = 跨 150 个场景的均值 95% CI；参考臂 Ref 单独占最左一格（不与目标档连线）。
图内文字全英文，字体 Times New Roman（msttcorefonts），数学字体同样指定 Times New Roman。
碰撞率不进图，放表 C1，避免面板拥挤。
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

import os

_REPO = Path(__file__).resolve().parents[1]
# SVO 可控性实验的读数目录（diag_svo_guidance.py 的输出）
ROOT = Path(os.environ.get('DIFFSVO_SVO_RUNS',
                           _REPO / 'eval_results/v10_svo_guidance_fix_20260916'))
OUT = Path(os.environ.get('DIFFSVO_SVO_OUT', _REPO / 'outputs/svo_controllability'))
SEEDS = [1000, 2000, 3000]
TARGETS = [-30.0, -15.0, -7.5, 0.0]   # −22.5 与 −30 逐位相同（控制器只认符号不认距离），故不单独画
REF_X = -40.0
REF_JIT = {1000: -1.6, 2000: 0.0, 3000: 1.6}   # Ref 列三组种子横向微错开，避免点重叠                          # 参考臂（不施加风格控制）单独占一个刻度位，与目标档用竖线隔开
DT = 0.1
# Okabe–Ito 配色：色觉障碍友好，转灰度仍可区分
COLORS = {1000: '#0072B2', 2000: '#D55E00', 3000: '#009E73'}
TNR_DIR = Path('/usr/share/fonts/truetype/msttcorefonts')


def setup_font():
    """把系统里的 Times New Roman 四个字重注册进 matplotlib。"""
    for f in ('Times_New_Roman.ttf', 'Times_New_Roman_Bold.ttf',
              'Times_New_Roman_Italic.ttf', 'Times_New_Roman_Bold_Italic.ttf'):
        p = TNR_DIR / f
        if p.exists():
            fm.fontManager.addfont(str(p))
    names = {f.name for f in fm.fontManager.ttflist}
    assert 'Times New Roman' in names, 'Times New Roman 未注册成功'
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Times New Roman'],
        # 数学字体也用 Times New Roman（含希腊字母 α 与 ≥），保证图内字体完全统一
        'mathtext.fontset': 'custom', 'mathtext.rm': 'Times New Roman',
        'mathtext.it': 'Times New Roman:italic', 'mathtext.bf': 'Times New Roman:bold',
        'mathtext.cal': 'Times New Roman', 'mathtext.sf': 'Times New Roman',
        'mathtext.tt': 'Times New Roman', 'mathtext.default': 'it', 'font.size': 8,
        'axes.labelsize': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 7.2,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
        'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5, 'grid.color': '0.6',
        'axes.spines.top': False, 'axes.spines.right': False,
        'figure.dpi': 200, 'savefig.dpi': 600, 'savefig.bbox': 'tight',
        'pdf.fonttype': 42, 'ps.fonttype': 42,      # 字体嵌入为 TrueType，投稿系统可检
    })


def cap_frac(dxdy):
    """|加速度| ≥ 5.9 m/s² 的帧占比（去掉第 0→1 帧接缝），逐样本。"""
    sp = np.linalg.norm(dxdy, axis=-1) / DT
    acc = np.diff(sp, axis=1)[:, 1:] / DT
    return (np.abs(acc) >= 5.9).mean(1)


def mean_ci(v):
    v = np.asarray(v, float)
    return v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))


def load(seed):
    d = ROOT / f'main5_s{seed}_as1_st0.5' / 'parts'
    arms = {'base': np.load(d / 'base.npz', allow_pickle=True)}
    for t in TARGETS:
        arms[t] = np.load(d / f'st0.5_tg{t:+g}.npz', allow_pickle=True)
    return arms


def ref_axis(ax):
    """把 x 轴设成 [Ref | −30 −15 0]，参考臂单独一格，避免用横点线代表参考水平。"""
    ax.axvline(-35.0, color='0.75', lw=0.7, ls='-', zorder=1)
    ax.set_xlim(-45, 5)
    ax.set_xticks([REF_X] + TARGETS)
    ax.set_xticklabels(['Ref'] + [('0' if v == 0 else f'\u2212{abs(v):g}') for v in TARGETS])
    ax.tick_params(axis='x', labelsize=6.8)            # 五档标签较密，x 轴字号单独调小


def panel_letter(ax, s):
    ax.text(-0.19, 1.06, s, transform=ax.transAxes, fontweight='bold', fontsize=9, va='bottom')


def main():
    setup_font()
    OUT.mkdir(parents=True, exist_ok=True)
    data = {s: load(s) for s in SEEDS}
    x = np.asarray(TARGETS, float)

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.55))

    # ---------- (a) 剂量-响应 ----------
    ax = axes[0, 0]
    for s in SEEDS:
        for who, ls, mk, mfc in (('ego', '-', 'o', None), ('agent', '--', 's', 'white')):
            key = f'alpha_hard_s1_{who}_T'
            ms, hs = zip(*[mean_ci(data[s][t][key]) for t in TARGETS])
            ax.errorbar(x, ms, yerr=hs, ls=ls, marker=mk, ms=3.2, mew=0.8, capsize=1.8,
                        elinewidth=0.8, lw=1.2, color=COLORS[s],
                        mfc=COLORS[s] if mfc is None else mfc, zorder=3)
            rm, rh = mean_ci(data[s]['base'][key])          # 参考臂：ego 与 key 各画各的
            ax.errorbar([REF_X + REF_JIT[s]], [rm], yerr=[rh], ls='none', marker=mk, ms=3.2, mew=0.8,
                        capsize=1.8, elinewidth=0.8, color=COLORS[s],
                        mfc=COLORS[s] if mfc is None else mfc, zorder=3)
    ax.set_xlabel(r'Target SVO $\alpha^{*}$ (deg)')
    ax.set_ylabel('Generated SVO (deg)\n' + r'($+$ cooperative / $-$ competitive)')
    ax.set_title('Dose–response')
    ref_axis(ax); panel_letter(ax, '(a)')

    # ---------- (b) 危险度 ----------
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

    # ---------- (c) 运动学代价 ----------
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

    # ---------- (d) 逐场景斜率分布 ----------
    ax = axes[1, 1]
    slopes = {s: np.array([np.polyfit(x, y, 1)[0]
                           for y in np.stack([data[s][t]['alpha_hard_s1_ego_T'] for t in TARGETS], 1)])
              for s in SEEDS}
    # 三条曲线共用一套分箱，且 0 恰在箱边界上（k*0.2），否则跨 0 的箱会把正负混在一起
    allv = np.concatenate(list(slopes.values()))
    k0, k1 = int(np.floor(allv.min() / 0.2)), int(np.ceil(allv.max() / 0.2))
    edges = np.arange(k0, k1 + 1) * 0.2
    for s in SEEDS:
        sl = slopes[s]
        ax.hist(sl, bins=edges, histtype='step', lw=1.2, color=COLORS[s],
                label=f'median {np.median(sl):+.2f}, {100 * (sl > 0).mean():.0f}% positive')
    ax.axvline(0, color='0.25', lw=0.8, ymax=0.62)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.38)        # 给图例留净空
    ax.set_xlabel('Per-scenario slope (deg generated / deg target)')
    ax.set_ylabel('Number of scenarios')
    ax.set_title('Ego dose–response slope (OLS over the four levels)')
    ax.legend(fontsize=6.6, loc='upper left', borderaxespad=0.3, handlelength=1.6,
              frameon=True, framealpha=1.0, facecolor='white', edgecolor='none')
    panel_letter(ax, '(d)')

    # ---------- 共用图例（颜色=种子基，线型/标记=车辆；菱形=场景级危险度） ----------
    # 顺序按 matplotlib 的列优先填充排好：第 1~2 列放三组种子，第 3 列放两辆车，第 4 列放菱形与 Ref 说明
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
