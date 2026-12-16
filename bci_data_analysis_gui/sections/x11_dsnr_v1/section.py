"""Shared cross-day dSNR figures for GUI X11 and the streamed report."""
from collections import defaultdict
from dataclasses import replace
from datetime import date

import matplotlib.dates as mdates
from matplotlib.figure import Figure
import numpy as np

from ...core.analysis import bh_fdr
from ..base import Section, SectionResult
from ..s05_anova_v1.section import channel_anova, tuning_cohort
from ..s16_dsnr_v1.section import calculate, METHOD

PANELS = (
    ('index', 'dSNR by run', 'Run in chronological order'),
    ('date', 'dSNR over time', 'Recording date'),
    ('tuned_channels', 'dSNR vs direction tuning', 'Direction-tuned channel count'),
    ('signal_channels', 'dSNR vs active channels', 'Channel count with signal'),
)
GROUPS = [('centerout', False, 'CO8 offline', '#21749a', 'o'),
          ('centerout', True, 'CO8 online', '#d75c32', 'o'),
          ('grid', False, 'Grid offline', '#21749a', 's'),
          ('grid', True, 'Grid online', '#d75c32', 's'),
          ('unknown', False, 'Other offline', '#21749a', '^'),
          ('unknown', True, 'Other online', '#d75c32', '^')]


def lowess(x, y, fraction=.3):
    """Robust local linear regression. Use distinct dates for bandwidth, runs for weights."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    days = np.unique(x)
    if len(days) < 3:
        return []
    k = min(len(days), max(3, int(np.ceil(fraction*len(days)))))
    robust = np.ones(len(y))
    # Evaluate the final fit on calendar days, including gaps between observations.
    grid = np.arange(days[0], days[-1]+1)
    fitted = np.full(len(grid), np.nan)
    for _ in range(3):
        for i, day in enumerate(grid):
            dx = x-day
            # Keep at least three distinct dates inside the tricube support.
            dist = np.sort(abs(days-day))
            radius = dist[k-1] * (1.25 if k == 3 else 1.0001)
            w = robust * (1-np.minimum(abs(dx)/radius, 1)**3)**3
            if not w.any():
                continue
            center = np.average(dx, weights=w)
            variance = w @ ((dx-center)**2)
            slope = (w*(dx-center)) @ y / variance if variance > 1e-12 else 0.
            fitted[i] = np.average(y, weights=w) - slope*center
        residual = abs(y-fitted[np.searchsorted(grid, x)])
        scale = np.median(residual)
        if scale < 1e-12:
            break
        robust = (1-np.minimum(residual/(6*scale), 1)**2)**2
    return [dict(date=mdates.num2date(d).date().isoformat(), dsnr_lowess=float(v))
            for d, v in zip(grid, fitted)]


def by_run(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['run_group']].append(row)
    runs = []
    for group, items in sorted(groups.items(), key=lambda pair: (pair[1][0]['date'], pair[0])):
        good = [r for r in items if r['dsnr'] is not None]
        row = {key: items[0][key] for key in ('date','run','task','online','run_group')}
        row.update(index=len(runs)+1, recordings=len(items), scored=len(good),
                   trials=sum(r['trials'] for r in items),
                   reason=' | '.join(r['reason'] for r in items if r['reason']))
        for key in ('dsnr', 'tuned_channels', 'signal_channels'):
            source = good or items
            values = [r[key] for r in source if r[key] is not None]
            row[key] = float(np.mean(values)) if len(values) == len(source) else None
        runs.append(row)
    return runs


def day_number(value):
    return mdates.date2num(date.fromisoformat(value))


def comparison(rows):
    runs = by_run(rows)
    good = [r for r in runs if r['dsnr'] is not None]
    dated = [r for r in good if r['date']]
    curve = lowess([day_number(r['date']) for r in dated], [r['dsnr'] for r in dated])
    result = SectionResult()
    result.summary.update(runs=len(runs), scored=len(good), lowess_fraction=.3)
    result.tables.update(dsnr_runs=runs, dsnr_recordings=rows)
    if curve:
        result.tables['dsnr_lowess'] = curve
    for key, title, label in PANELS:
        fig = Figure(figsize=(11, 6.5), layout='constrained')
        ax = fig.subplots()
        selected = dated if key == 'date' else [r for r in good if r[key] is not None]
        for task, online, name, color, marker in GROUPS:
            subset = [r for r in selected if r['task'] == task and r['online'] == online]
            if not subset:
                continue
            xs = [day_number(r[key]) if key == 'date' else r[key] for r in subset]
            ax.scatter(xs, [r['dsnr'] for r in subset], c=color, marker=marker, s=49,
                       label=name, alpha=.77, edgecolors='white', linewidths=.5, zorder=3)
        data = {'runs': runs}
        if key == 'date':
            locator = mdates.AutoDateLocator(minticks=3, maxticks=9, interval_multiples=False)
            locator.intervald[mdates.DAILY] = [1, 2, 3, 7, 14, 21]
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
            ax.tick_params(axis='x', labelrotation=25)
            if curve:
                ax.plot([day_number(r['date']) for r in curve], [r['dsnr_lowess'] for r in curve],
                        color='#20282f', lw=2.2, label='dSNR LOWESS Curve', zorder=4)
                data['lowess'] = curve
                if len(curve) <= 8:
                    ax.set_xticks([day_number(r['date']) for r in curve])
            elif selected:
                days = [day_number(r['date']) for r in selected]
                ax.set_xlim(min(days)-.5, max(days)+.5)
                ax.set_xticks(sorted(set(days)))
                ax.text(.02, .04, 'LOWESS needs at least 3 dates', transform=ax.transAxes)
        if key == 'index':
            step = max(1, int(np.ceil(len(runs)/14)))
            ticks = runs[::step]
            ax.set_xticks([r['index'] for r in ticks],
                          [r['date'][5:]+' / '+r['run'].split('-')[1] if r['run'].startswith('run-')
                           else str(r['index']) for r in ticks], rotation=40, ha='right')
            ax.set_xlim(.4, len(runs)+.6)
        if selected:
            ax.legend(frameon=False, loc='best', fontsize=10)
        else:
            ax.text(.5,.5,'No eligible runs', transform=ax.transAxes, ha='center')
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        ax.set(xlabel=label, ylabel='dSNR value', title=f'{title}    |    {len(selected)} / {len(runs)} runs')
        result.add_figure(title, fig, method=METHOD + ' Equal recording means within a run. '
                          'S05 BH-FDR count; signal = any code > 0. Robust LOWESS span 0.3.', data=data)
    return result


class CrossDSNR(Section):
    id = 'x11'
    mode = 'cross'
    min_recordings = 1
    title = '跨天 dSNR'
    description = '各 run 独立解码，比较日期、方向调谐通道数和有信号通道数'
    source_sections = ('s16', 's05')

    def run(self, ctx):
        from ...reporting import report_run_group
        settings = ctx.params['_source_sections']
        alpha = settings['s05']['params']['alpha']
        rows = []
        for session, cohort in zip(ctx.sessions, ctx.cohorts):
            ctx.check_cancel()
            ctx.progress('dSNR · ' + session.label)
            row, _ = calculate(session, ctx.criteria, settings['s16']['params'])
            local = replace(ctx, sessions=[session], cohorts=[cohort])
            tuned = None
            if tuning_cohort(local).n >= 16:
                stats, x, _ = channel_anova(local)
                active = x.std(0) > 1e-12
                tuned = int((active & (bh_fdr(stats['p'], np.flatnonzero(active)) < alpha)).sum())
            row.update(tuned_channels=tuned, alpha=alpha, xdf=str(session.recording.path),
                       run_group=report_run_group(session.recording))
            rows.append(row)
        return comparison(rows)


SECTION = CrossDSNR()
