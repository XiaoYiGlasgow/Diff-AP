"""Diff-SVO 逐时刻 SVO 读出（时变曲线图用）。

与 src/shared/utils/svo_torch.py 的 compute_ego_svo_torch_timevarying 同公式，
只改三个读出侧参数（不改生成、不改 guidance）：
  1) 加速度先做 W 帧时间平滑再进软门（交接件 R1，但窗口从 7 扩到 25）
  2) sigmoid_scale 5.0 -> 1.6（门的过渡带宽与实测加速度量程匹配）
  3) 加减速阈值 -3/+2 -> 0/0（平滑后加速度量程仅 ±3，原阈值卡在量程边缘）
δ0 保持 0，与 headline 生成配置一致 —— 不存在生成/解读双口径。
"""
import math
import numpy as np
from pathlib import Path

DT = 0.1
W_DEFAULT = 25
SC_DEFAULT = 1.6
THR_DEFAULT = 0.0


def smooth(a: np.ndarray, w: int) -> np.ndarray:
    """等权滑动平均，边缘用 edge padding，输出长度不变。"""
    if w <= 1:
        return a
    k = np.ones(w) / w
    return np.convolve(np.pad(a, (w // 2, w // 2), mode='edge'), k, mode='valid')[:len(a)]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def alpha_series(dxdy, hist, other_pos, w=W_DEFAULT, sc=SC_DEFAULT,
                 thr=THR_DEFAULT, sfy=0.0, drop_seam=True):
    """返回 (alpha_deg (T,), dist (T,), accel_smoothed (T,))。

    dxdy      : (T,2) 逐步位移增量
    hist      : (T_hist,5) 历史 [x, y, heading, vx, vy]，只用最后一帧
    other_pos : (T,2) 对方绝对位置
    drop_seam : 丢掉首帧接缝伪影（硬投影不约束 history 末速度 -> 第 0 帧这一跳）
    """
    speeds = np.linalg.norm(dxdy, axis=-1) / DT
    v0 = math.hypot(float(hist[-1, 3]), float(hist[-1, 4]))
    accel = np.diff(np.concatenate([[v0], speeds])) / DT
    if drop_seam:
        accel[0] = accel[1]
    accel = smooth(accel, w)

    yield_t = _sigmoid((-accel - thr) * sc)
    aggr_t = _sigmoid((accel - thr) * sc)

    pos = hist[-1, :2] + np.cumsum(dxdy, axis=0)
    dist = np.linalg.norm(other_pos - pos, axis=-1).clip(min=0.1)
    social = np.maximum(8.0 - dist, 0.0) / 8.0

    x = 1.0 - 0.10 * yield_t + 0.15 * aggr_t
    y = 0.15 * yield_t - 0.10 * aggr_t + sfy * social
    return np.degrees(np.arctan2(y, np.maximum(x, 0.1))), dist, accel


def lag1(a: np.ndarray) -> float:
    a = a - a.mean()
    s = (a * a).sum()
    return float((a[:-1] * a[1:]).sum() / s) if s > 1e-12 else float('nan')


def smooth_display(y, t, mode='spline', n_fine=300, lam=0.02, pad=15):
    """仅用于可视化的曲线平滑，不改变读出数值。返回 (t_fine, y_fine)。

    spline : 三次平滑样条；两端先做奇反射补边（pad 帧），消除端点越界
             （43×2 条上越出原值域 max 0.06°、越出理论上下限 0 条；峰值损失中位 0.42°、峰位零偏移）
    bezier : 全局 Bézier，全部采样点作控制点（峰值损失中位 0.64°、峰位偏移 0.1 s）
    pchip  : 阶梯曲线保形平滑（累加版用）。y 视为 step-post 序列，t[-1] 为末段终点；
             每个恒值段内放节点（段长 < 2·half 放段中点，否则放在距两端各 half 处），PCHIP 单调插值连接。
             不越出阶梯值域、段值（含峰值）原样保留，过渡宽度约 ±half（默认 0.25 s，与计数前 0.5 s 居中平滑一致）
    raw    : 原折线
    """
    from math import comb
    from scipy.interpolate import make_smoothing_spline, PchipInterpolator
    y = np.asarray(y, float)
    tf = np.linspace(t[0], t[-1], n_fine)
    if mode == 'raw':
        return t, y
    if mode == 'pchip':
        half = 0.25
        edges = np.r_[0, np.where(np.diff(y) != 0)[0] + 1, len(y)]
        kt, ky = [float(t[0])], [float(y[0])]
        for i, j in zip(edges[:-1], edges[1:]):
            start, end = float(t[i]), float(t[j] if j < len(y) else t[-1])
            if end - start < 2 * half:
                pts = [(start + end) / 2]
            else:
                pts = [start + half, end - half]
            for p in pts:
                if p > kt[-1] + 1e-9:
                    kt.append(p); ky.append(float(y[i]))
        if float(t[-1]) > kt[-1] + 1e-9:
            kt.append(float(t[-1])); ky.append(float(y[-1]))
        return tf, PchipInterpolator(np.array(kt), np.array(ky))(tf)
    if mode == 'spline':
        k = min(pad, len(y) - 2)
        dt = t[1] - t[0]
        yp = np.r_[2 * y[0] - y[k:0:-1], y, 2 * y[-1] - y[-2:-k - 2:-1]]
        tp = np.r_[t[0] - dt * np.arange(k, 0, -1), t, t[-1] + dt * np.arange(1, k + 1)]
        return tf, make_smoothing_spline(tp, yp, lam=lam)(tf)
    if mode == 'bezier':
        n = len(y) - 1
        s_ = np.linspace(0, 1, n_fine)
        B = np.array([comb(n, i) * s_ ** i * (1 - s_) ** (n - i) for i in range(n + 1)])
        return tf, B.T @ y
    raise ValueError(mode)


# ─────────────────────────────────────────────────────────────────────────────
# 累加式时变 SVO（设计定义）：当前时刻初始角度 = 过去真实历史帧的行为累加；
# 此后每个未来时刻在初始累加量上继续累加该时刻的行为，α(t) 由累加后的 (x, y) 求角。
# 与 danger_score.py:246 compute_agent_svo 的「单位圆累加模型」同一套常数与硬阈值计数，
# 区别只在：按时间逐步累加（给出 α(t) 序列），而不是整条轨迹一次数完。
# ─────────────────────────────────────────────────────────────────────────────
HIST_REAL_START = 20      # _full 数据集 history 前 20 帧为零填充（ttc_filter 前向补 0）
ACC_SMOOTH_DEFAULT = 1    # 计数前不平滑；要复现 0.5 s 平滑的旧口径时显式传 acc_smooth=5


def smooth_trunc(a: np.ndarray, w: int) -> np.ndarray:
    """等权滑动平均（w 取奇数），边缘截断窗口：只对窗口内实际存在的帧求平均，输出长度不变。

    不用 smooth() 的 edge padding：那会把端点值复制进窗口，端点大加速度（如接缝余波）
    被放大成相邻 1–2 帧的假事件（实测 2167319f key 第 1–2 帧、84f85e6b ego 第 1/59 帧）。
    """
    a = np.asarray(a, float)
    if w <= 1:
        return a
    # 偶数窗 'same' 卷积不居中（事件整体后移半帧）；len(a)<w 时 'same' 返回长度为 w，均会静默出错
    assert w % 2 == 1, f'smooth_trunc 窗口须为奇数，得到 {w}'
    assert len(a) >= w, f'序列长度 {len(a)} 小于窗口 {w}'
    k = np.ones(w)
    return np.convolve(a, k, mode='same') / np.convolve(np.ones_like(a), k, mode='same')


def _events(accel, dth=3.0, ath=2.0):
    """硬阈值计数：返回逐帧 (让行 0/1, 抢行 0/1)。"""
    return (accel < -dth).astype(float), (accel > ath).astype(float)


def alpha_cumulative(fut_speed, hist, dth=3.0, ath=2.0, acc_smooth=ACC_SMOOTH_DEFAULT,
                     d_yield=(-0.10, 0.15), d_aggr=(0.15, -0.10)):
    """累加式 α(t)。

    fut_speed : (T,) 未来各帧速度 m/s（第 0 帧为当前时刻之后第一步）
    hist      : (40,5) 历史 [x,y,heading,vx,vy]，只用真实段 HIST_REAL_START: 的 vx,vy
    acc_smooth: 计数前对加速度做的滑动平均窗（1 = 不平滑，即原版；默认 5 = 0.5 s），边缘截断窗口
    返回 dict(alpha(T,), Y(T,), A(T,), Y0, A0, alpha0)
    未来第 0 帧与当前时刻之间的接缝加速度不计（硬投影不约束该跳，属伪影）。
    """
    sp_h = np.hypot(hist[HIST_REAL_START:, 3], hist[HIST_REAL_START:, 4])
    acc_h = smooth_trunc(np.diff(sp_h) / DT, acc_smooth)
    yh, ah = _events(acc_h, dth, ath)
    Y0, A0 = yh.sum(), ah.sum()
    acc_f = np.r_[0.0, np.diff(fut_speed) / DT]      # 第 0 帧不计接缝
    acc_f[1:] = smooth_trunc(acc_f[1:], acc_smooth)
    yf, af = _events(acc_f, dth, ath); yf[0] = af[0] = 0.0
    Y = Y0 + np.cumsum(yf); A = A0 + np.cumsum(af)
    x = np.maximum(1.0 + d_yield[0] * Y + d_aggr[0] * A, 0.1)
    y = d_yield[1] * Y + d_aggr[1] * A
    al = np.degrees(np.arctan2(y, x))
    a0 = float(np.degrees(np.arctan2(d_yield[1] * Y0 + d_aggr[1] * A0,
                                     max(1 + d_yield[0] * Y0 + d_aggr[0] * A0, 0.1))))
    return dict(alpha=al, Y=Y, A=A, Y0=Y0, A0=A0, alpha0=a0, yf=yf, af=af)


# ─────────────────────────────────────────────────────────────────────────────
# key agent 初始 SVO 的历史速度（key 初值按真实过去累加，而非固定 0°）。
# pkl 里的 agent_history 是旧预处理取到的当前时刻之后 0.95 s 未来（20 Hz，部分场景不是同一辆车），不能用；
# 真实过去由 extract_key_past_nuplan.py 从 nuPlan 按轨迹匹配取回（tracker 速度字段，10 Hz，20 个样本）。
# ─────────────────────────────────────────────────────────────────────────────
KEY_PAST_ROOT = Path(__file__).resolve().parents[1] / 'viz_v10_bev' / 'key_past_nuplan'
KEY_MATCH_OK_M = 0.5
_KEY_PAST_INDEX = None


def _key_past_index():
    """(scenario_name, key_agent_id) → 提取记录。先读根目录 summary（11 个场景试做），再读 all_speed_full/（全量），后读的覆盖先读的。"""
    global _KEY_PAST_INDEX
    if _KEY_PAST_INDEX is None:
        import json
        idx = {}
        files = sorted(KEY_PAST_ROOT.glob('summary_*.json')) + sorted((KEY_PAST_ROOT / 'all_speed_full').glob('summary_*.json'))
        for f in files:
            J = json.load(open(f))
            for r in (J['results'] if isinstance(J, dict) else J):
                if r.get('status') == 'ok':
                    idx[(str(r['token']), int(r['key_agent_id_pkl']))] = r
        _KEY_PAST_INDEX = idx
    return _KEY_PAST_INDEX


def key_hist_from_nuplan(scenario_name, key_agent_id):
    """返回 (hist, found)。hist 为 (HIST_REAL_START+20, 5) 数组，只在 [HIST_REAL_START:, 3] 放 key 过去 20 个速度样本
    （alpha_cumulative 只用 hypot(vx, vy)），供 alpha_cumulative(fut_speed, hist) 算 key 初始 SVO；
    缺值时只用末尾连续有效段，前面补首个有效值（平直、不产生事件）。
    未提取、身份匹配不可靠（最小误差 > 0.5 m 或次小 < 2×最小 + 1 m）或有效段 < 2 个样本时，返回全零（等价 0°）与 found=False。"""
    zero = np.zeros((HIST_REAL_START + 20, 5))
    r = _key_past_index().get((str(scenario_name), int(key_agent_id)))
    if r is None or not (r['key_match_err_m'] <= KEY_MATCH_OK_M
                         and r['key_match_second_err_m'] >= 2 * r['key_match_err_m'] + 1.0):
        return zero, False
    sp = np.asarray(r['key_speed_vel'], float)
    bad = ~np.isfinite(sp)
    tail = sp[np.where(bad)[0].max() + 1:] if bad.any() else sp
    if len(tail) < 2:
        return zero, False
    sp = sp.copy()
    sp[:len(sp) - len(tail)] = tail[0]
    hist = np.zeros((HIST_REAL_START + len(sp), 5))
    hist[HIST_REAL_START:, 3] = sp
    return hist, True
