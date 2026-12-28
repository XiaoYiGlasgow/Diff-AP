"""Diff-SVO  Every moment. SVO  Read out (time curved)).

with src/shared/utils/svo_torch.py It’s... compute_ego_svo_torch_timevarying  Same formula,
 Only three reading side parameters are changed (no change generation, no change) guidance):
  1)  Let’s go faster. W  Frame time smoothed and then went to the soft door (transaction of the message) R1,But the window is from 7 - To. 25)
  2) sigmoid_scale 5.0 -> 1.6(The bridge of the door matches the measured acceleration scale.)
  3)  Add a speed reduction threshold -3/+2 -> 0/0(The acceleration scale after smoothing is only ±3, Original threshold is stuck at the edge of the scale)
δ0  Hold 0,with headline  Generate configurations consistent - no generation/ Interpret double caliber.
"""
import math
import numpy as np
from pathlib import Path

DT = 0.1
W_DEFAULT = 25
SC_DEFAULT = 1.6
THR_DEFAULT = 0.0


def smooth(a: np.ndarray, w: int) -> np.ndarray:
    """The right to slide average, the edge. edge padding, Output length unchanged."""
    if w <= 1:
        return a
    k = np.ones(w) / w
    return np.convolve(np.pad(a, (w // 2, w // 2), mode='edge'), k, mode='valid')[:len(a)]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def alpha_series(dxdy, hist, other_pos, w=W_DEFAULT, sc=SC_DEFAULT,
                 thr=THR_DEFAULT, sfy=0.0, drop_seam=True):
    """ Back (alpha_deg (T,), dist (T,), accel_smoothed (T,)).

    dxdy      : (T,2)  Stepover Incremental
    hist      : (T_hist,5)  History [x, y, heading, vx, vy], Only the last frame.
    other_pos : (T,2) The other side’s definitely in position.
    drop_seam :  Drop the first frame and the false. history  End Speed -> I’m not sure. 0 The frame jumps.)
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
    """ Only for visualized curve smoothing, without changing the readout value. (t_fine, y_fine).

    spline :  3 smooth lines; first double-responder side(pad ) ) , remove endpoints from the border
             (43×2  Exceeding original field on the bar max 0.06°,  Over the theoretical floor. 0  bars;median peak loss 0.42°,  Peak Zero Offset)
    bezier :  Global Bézier, All sample points for control points (medium-scale loss of peak value) 0.64°,  Peak Offset 0.1 s)
    pchip  : Stairwell smooth (aggregated)).y  Consider step-post Sequence,t[-1] For the end of the end of the section.;
             Node in each constant segment (long segment) < 2·half  Put a little bit in the section or we’ll put it at the end. half  Location),PCHIP  Single-tip-input connection.
              Keep the stairwell range, segment (with peaks) as it stands, transition width approximately ±half( Default 0.25 s,& Before Count 0.5 s  Centred Smooth)
    raw    :  Original Crack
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
#  Time change when cumulative SVO( Design definition: Initial angle at present = The actions of the real historical framework of the past are cumulative.;
# And then at each future moment, we continue to add to the behaviour of that moment at the initial cumulative level.,α(t)  From the cumulative (x, y) Paging for an angle..
# with danger_score.py:246 compute_agent_svo It’s...「 Unit Round Plus Model」 Same set of constants and hard threshold counts,
# The difference is only: cumulative over time (with α(t) (sequence) instead of the whole track count at once..
# ─────────────────────────────────────────────────────────────────────────────
HIST_REAL_START = 20      # _full  Dataset history  Front 20  Frame is zero fill(ttc_filter  Forward 0)
ACC_SMOOTH_DEFAULT = 1    #  Unsmooth before counting; to repeat 0.5 s A smooth old-calibre, visible transmission. acc_smooth=5


def smooth_trunc(a: np.ndarray, w: int) -> np.ndarray:
    """ Equal rights slide average(w  Take odd numbers), edge cut windows: average only for the frame actually in the window, with the output length unchanged.

    No, I’m fine. smooth() It’s... edge padding:It will copy the endpoint value into the window, with a large acceleration of the endpoint (e.g., suture after-suture waves))
    Zoomed in to the next. 1–2 Fake events in frame (actually measured) 2167319f key I’m not sure. 1–2  Frame, 84f85e6b ego I’m not sure. 1/59  Frame).
    """
    a = np.asarray(a, float)
    if w <= 1:
        return a
    #  Even Windows 'same' No volume centre (sizing the whole event back half frame));len(a)<w  Time 'same'  Returns with length w,# It’s all quiet and wrong #
    assert w % 2 == 1, f'smooth_trunc  Window must be odd, get {w}'
    assert len(a) >= w, f'Sequence Length {len(a)}  Less than Window {w}'
    k = np.ones(w)
    return np.convolve(a, k, mode='same') / np.convolve(np.ones_like(a), k, mode='same')


def _events(accel, dth=3.0, ath=2.0):
    """ Hard threshold values: return frame-by-frame ( Make way. 0/1, He’s a robber. 0/1)."""
    return (accel < -dth).astype(float), (accel > ath).astype(float)


def alpha_cumulative(fut_speed, hist, dth=3.0, ath=2.0, acc_smooth=ACC_SMOOTH_DEFAULT,
                     d_yield=(-0.10, 0.15), d_aggr=(0.15, -0.10)):
    """Accumulation α(t).

    fut_speed : (T,)  Future frame speeds m/s(I’m not sure. 0  Frame is the first step after the moment.)
    hist      : (40,5)  History [x,y,heading,vx,vy], Only real ones. HIST_REAL_START: It’s... vx,vy
    acc_smooth:  Slided average window before counting acceleration(1 =  unsmoking, i.e. original; default 5 = 0.5 s), Edge Break Window
     Back dict(alpha(T,), Y(T,), A(T,), Y0, A0, alpha0)
     Future 0 The suture acceleration between the frame and the current moment is impeccable.).
    """
    sp_h = np.hypot(hist[HIST_REAL_START:, 3], hist[HIST_REAL_START:, 4])
    acc_h = smooth_trunc(np.diff(sp_h) / DT, acc_smooth)
    yh, ah = _events(acc_h, dth, ath)
    Y0, A0 = yh.sum(), ah.sum()
    acc_f = np.r_[0.0, np.diff(fut_speed) / DT]      # I’m not sure. 0 The frame doesn’t count the stitches.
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
# key agent  Initial SVO  History speed(key The initial value is added to the real past, not fixed 0°).
# pkl - Yes. agent_history It’s after the current moment of the old pre-processing. 0.95 s  Future(20 Hz, Part of the scene is not the same car.;
# The real history. extract_key_past_nuplan.py  From nuPlan  Matching to track(tracker  Speed Field,10 Hz,20 A sample.).
# ─────────────────────────────────────────────────────────────────────────────
KEY_PAST_ROOT = Path(__file__).resolve().parents[1] / 'viz_v10_bev' / 'key_past_nuplan'
KEY_MATCH_OK_M = 0.5
_KEY_PAST_INDEX = None


def _key_past_index():
    """(scenario_name, key_agent_id) →  Extracts records. Read the root directory first summary(11  Let’s try it again. all_speed_full/( Full) after reading, the over-cover first read."""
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
    """ Back (hist, found).hist Yes (HIST_REAL_START+20, 5)  array, only [HIST_REAL_START:, 3]  Fire! key Go on. 20 A speed sample.
    (alpha_cumulative  Only hypot(vx, vy)),For alpha_cumulative(fut_speed, hist) Yeah. key  Initial SVO;
     Only end-of-term and end-of-term useful segment with the first active value (stand, no event).
     Unextracted, unreliable identification (minimum error) > 0.5 m  Or a little bit. < 2× Min + 1 m) or valid paragraph < 2  Return to zero for each sample 0°)with found=False."""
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
