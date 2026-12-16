"""Within-run dSNR, adapted from Hahn et al. (2026), Supplementary Methods 2.4.1."""
import numpy as np
from matplotlib.figure import Figure

from ... import config as C
from ...core.filters import apply_filter
from ...decoders._blas import single_thread
from ..base import Param, Section, SectionResult

TITLE = 'Held-out direction vectors'
METHOD = ('300 ms of transmitted spike counts after a fixed reaction delay. Fit position error '
          'by OLS per frame, then calibrate trial means on training blocks only. '
          'Pool held-out predictions. dSNR = a / mean(1.4826 * median(abs(y - a u), axis=0)).')


def score(u, y):
    """Shared scalar gain, robust component-wise noise, no decibel transform."""
    a = float(np.sum(u*y) / np.sum(u*u))
    sx, sy = 1.4826 * np.median(np.abs(y-a*u), axis=0)
    noise = float((sx+sy)/2)
    if not np.isfinite(noise) or noise <= 1e-12:
        raise ValueError('Zero or invalid residual scale')
    return dict(dsnr=a/noise, gain=a, sigma=noise, sigma_x=float(sx), sigma_y=float(sy))


def windows(session, criteria, delay, min_distance):
    cohort = apply_filter(session, criteria.with_(window_start=delay, window_end=delay+.3,
                                                  require_window_within_trial=True))
    trials, features, errors = [], [], []
    for row in cohort.rows:
        left = row['start'] + delay
        right = left + .3
        i, j = np.searchsorted(session.neural_times, [left, right])
        idx = session.active_cursor(row)
        if j <= i or len(idx) < 2 or right > row['end'] + 1e-8:
            continue
        times = session.cursor_times[idx]
        support = times[(times >= left) & (times < right)]
        if not len(support) or np.diff(np.r_[left, support, right]).max() > criteria.velocity_cursor_gap:
            continue
        target = np.array([row['target_x'], row['target_y']])
        if np.linalg.norm(target-session.cursor[idx[0], :2]) <= min_distance:
            continue
        frame_times = session.neural_times[i:j]
        position = np.column_stack([np.interp(frame_times, times, session.cursor[idx, col])
                                    for col in (C.C_X, C.C_Y)])
        error = target-position
        if not np.isfinite(error).all() or np.linalg.norm(error.mean(0)) < 1e-10:
            continue
        trials.append(dict(trial=int(row['trial_id']), block=int(row['block']), frames=j-i))
        features.append(session.counts[i:j])
        errors.append(error)
    return trials, features, errors


def decode(trials, features, errors):
    blocks = np.array([t['block'] for t in trials])
    unique = np.unique(blocks)
    folds = np.empty(len(blocks), int)
    for k, group in enumerate(np.array_split(unique, min(5, len(unique)))):
        folds[np.isin(blocks, group)] = k
    x = np.concatenate(features).astype(float)
    e = np.concatenate(errors)
    lengths = [len(f) for f in features]
    frame_fold = np.repeat(folds, lengths)
    means = np.array([f.mean(0) for f in features])
    unit = np.array([v.mean(0) for v in errors])
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    pred = np.empty_like(unit)
    with single_thread():
        for k in np.unique(folds):
            train = folds != k
            frames = frame_fold != k
            xt, et = x[frames], e[frames]
            mx, me = xt.mean(0), et.mean(0)
            active = xt.max(0) != xt.min(0)
            if not active.any():
                raise ValueError('No varying channels in training blocks')
            w = np.linalg.lstsq((xt-mx)[:, active], et-me, rcond=None)[0]
            # A linear map commutes with averaging across each trial window.
            y = (means-mx)[:, active] @ w + me
            coef, _, rank, _ = np.linalg.lstsq(np.c_[unit[train], np.ones(train.sum())],
                                               y[train], rcond=None)
            if rank < 3 or np.linalg.cond(coef[:2]) > 1e8:
                raise ValueError('Insufficient direction coverage or singular calibration')
            pred[~train] = np.linalg.solve(coef[:2].T, (y[~train]-coef[2]).T).T
    metrics = score(unit, pred)
    for t, u, y, fold in zip(trials, unit, pred, folds):
        t.update(fold=int(fold)+1, ux=u[0], uy=u[1], decoded_x=y[0], decoded_y=y[1])
    return metrics


def calculate(session, criteria, params):
    trials, features, errors = windows(session, criteria, params['delay_ms']/1000, params['min_distance'])
    blocks = len({t['block'] for t in trials})
    row = dict(date=session.recording.date, run=session.recording.run_name, task=session.task_mode,
               online=session.recording.online, recording=session.label, trials=len(trials), blocks=blocks,
               signal_channels=int(np.count_nonzero(session.counts.max(axis=0, initial=0))),
               delay_ms=params['delay_ms'], min_distance=params['min_distance'], dsnr=None, reason='')
    if len(trials) < params['min_trials'] or blocks < params['min_blocks']:
        row['reason'] = f"Need {params['min_trials']} trials and {params['min_blocks']} blocks"
    else:
        try:
            row.update(decode(trials, features, errors))
        except (ValueError, np.linalg.LinAlgError) as exc:
            row['reason'] = str(exc)
    return row, trials if row['dsnr'] is not None else []


def vectors(row, trials):
    fig = Figure(figsize=(8, 7), layout='constrained')
    ax = fig.subplots()
    if not trials:
        ax.text(.5, .5, row['reason'], transform=ax.transAxes, ha='center')
        ax.set_axis_off()
    else:
        vals = lambda key: np.array([float(t[key]) for t in trials])
        degrees = np.degrees(np.arctan2(vals('uy'), vals('ux'))) % 360
        theta = np.linspace(0, 2*np.pi, 361)
        ax.plot(np.cos(theta), np.sin(theta), '--', color='#939ca5')
        ax.axhline(0, lw=.7, color='#cfd7dc')
        ax.axvline(0, lw=.7, color='#cfd7dc')
        dots = ax.scatter(vals('decoded_x'), vals('decoded_y'), c=degrees, cmap='twilight_shifted',
                          vmin=0, vmax=360, alpha=.8, s=28)
        fig.colorbar(dots, ax=ax, shrink=.72, ticks=range(0, 361, 90), label='Target direction (deg)')
        ax.set(aspect='equal', xlabel='Decoded x', ylabel='Decoded y')
        ax.spines[['top', 'right']].set_visible(False)
    value = 'N/A' if not trials else f"{row['dsnr']:.3f}"
    ax.set_title(f"dSNR = {value}    |    {row['trials']} trials    |    {row['blocks']} blocks")
    fig.suptitle(row['recording'].replace(' · ', '\n', 1), fontsize=11)
    return fig


class DSNR(Section):
    id = 's16'
    title = 'dSNR 解码信噪比'
    description = '按 block 留出验证，用 300 ms 神经计数估计目标方向解码信噪比'
    params = (
        Param('delay_ms', '固定反应延迟 / ms', 'int', 200, minimum=0, maximum=1000),
        Param('min_distance', '起始目标距离下限（光标坐标）', 'float', 0., minimum=0.),
        Param('min_trials', '最少有效 trial 数', 'int', 50, minimum=6),
        Param('min_blocks', '最少 block 数', 'int', 4, minimum=2),
    )

    def run(self, ctx):
        summary, trials = calculate(ctx.session, ctx.criteria, ctx.params)
        result = SectionResult()
        result.summary.update(summary)
        result.tables['dsnr_run'] = [summary]
        if trials:
            result.tables['dsnr_trials'] = trials
        else:
            result.notes.append(summary['reason'])
        result.add_figure(TITLE, vectors(summary, trials), method=METHOD, data=result.tables.copy())
        return result


SECTION = DSNR()
