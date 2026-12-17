"""Figure 3d daily-mean trend adapted to the run-level spike counts in S16."""
from collections import defaultdict
from datetime import date
import json
from pathlib import Path

import matplotlib.dates as mdates
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess

from . import storage
from .control_comparison import config_path
from .core.run_config import naming_config

FRAC = .30
VIEWS = (
    ('05_daily_LOWESS_all', 'All runs', None),
    ('06_daily_LOWESS_offline', 'Offline only', 'offline'),
    ('07_daily_LOWESS_BCI', 'BCI only', 'BCI'),
)


def control_mode(run):
    if not run['online']:
        return 'offline'
    # Some legacy recordings have a synthetic run_group and no saved config.
    folder = Path(run['run_group'])
    path = config_path(folder) if folder.is_dir() else None
    if path:
        cfg = json.loads(path.read_text(encoding='utf-8-sig'))
        fields = naming_config(cfg)
        disabled = (cfg.get('REALTIME_DECODER') or {}).get('ENABLED') is False
        if fields['bci_assist_only'] or (fields['bci_target_assist_enabled'] and
                                        (disabled or fields['bci_velocity_scale'] == 0)):
            return 'assist_only'
    return 'BCI'


def daily_means(runs):
    grouped = defaultdict(list)
    for run in runs:
        grouped[run['date']].append(run['dsnr'])
    dates = sorted(grouped)
    x = [date.fromisoformat(d).toordinal() for d in dates]
    means = [float(np.mean(grouped[d])) for d in dates]
    fitted = lowess(means, x, frac=FRAC, return_sorted=True)[:, 1] if len(x) >= 3 else means
    return [dict(date=d, n_runs=len(grouped[d]), dsnr_mean=y, dsnr_lowess=float(fit))
            for d, y, fit in zip(dates, means, fitted, strict=True)]


def _day(r, implant):
    if implant:
        return (date.fromisoformat(r['date']) - implant).days
    return mdates.date2num(date.fromisoformat(r['date']))


def trend_figure(title, runs, daily, limits, implant):
    fig = Figure(figsize=(11, 6.5), layout='constrained')
    ax = fig.subplots()
    for mode, label, color, marker in (
            ('offline', 'Offline', '#21749a', 'o'), ('BCI', 'BCI', '#d75c32', 'o'),
            ('assist_only', 'Assist only', '#8463ad', '^')):
        group = [r for r in runs if r['control_mode'] == mode]
        if group:
            ax.scatter([_day(r, implant) for r in group], [r['dsnr'] for r in group],
                       s=32, marker=marker, color=color, alpha=.64, label=label, linewidths=0)
    if daily:
        days = [_day(r, implant) for r in daily]
        ax.scatter(days, [r['dsnr_mean'] for r in daily], facecolor='white',
                   edgecolor='black', s=38, label='Daily mean', zorder=4)
        ax.plot(days, [r['dsnr_lowess'] for r in daily], color='black', lw=2.4,
                label='Daily LOWESS (0.30)' if len(days) >= 3 else '_nolegend_')
        ax.legend(frameon=False, ncol=5, loc='lower center', bbox_to_anchor=(.5, 1.0), fontsize=10)
    else:
        ax.text(.5, .5, 'No eligible runs', transform=ax.transAxes, ha='center')
    if limits:
        left, right, bottom, top = limits
        ax.set_xlim(left-.6, right+.6)
        ax.set_ylim(bottom, top)
        if right-left <= 7:
            ax.set_xticks(range(int(left), int(right)+1))
        elif implant:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True))
        else:
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=9))
        if not implant:
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax.tick_params(axis='x', labelrotation=25)
    else:
        ax.set_xticks([])
    ax.grid(axis='y', alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set(xlabel='Days since implantation' if implant else 'Recording date', ylabel='dSNR value')
    fig.suptitle(f'{title}   |   {len(runs)} runs   ·   {len(daily)} days')
    return fig


def export_daily_trends(folder, runs, save, implant=None):
    valid = [dict(r, control_mode=control_mode(r)) for r in runs
             if r['date'] and r['dsnr'] is not None and np.isfinite(r['dsnr'])]
    limits = None
    if valid:
        dates = [_day(r, implant) for r in valid]
        values = [r['dsnr'] for r in valid]
        pad = max(.15, np.ptp(values)*.1)
        limits = min(dates), max(dates), min(0., min(values)-pad), max(values)+pad
    info = {}
    for name, title, mode in VIEWS:
        subset = [r for r in valid if mode is None or r['control_mode'] == mode]
        daily = daily_means(subset)
        for row in daily:
            row['days_since_implant'] = _day(row, implant) if implant else None
        save(trend_figure(title, subset, daily, limits, implant), folder/name)
        table = folder/(name+'.csv')
        if daily:
            storage.write_csv(table, daily)
        else:
            table.write_text('date,n_runs,dsnr_mean,dsnr_lowess,days_since_implant\n', encoding='utf-8-sig')
        info[name] = dict(runs=len(subset), days=len(daily), smoothed=len(daily) >= 3)
    return dict(frac=FRAC, views=info, implant_date=implant.isoformat() if implant else None,
                assist_only=[r['run_group'] for r in valid
                                                  if r['control_mode'] == 'assist_only'])
