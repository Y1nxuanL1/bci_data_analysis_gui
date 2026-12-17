"""Render S16 trial vectors and X11 comparisons without loading XDFs a second time."""
from pathlib import Path

from . import config, storage
from .report_layout import DSNR_CATEGORY
from .report_dsnr_daily import export_daily_trends
from .core.style import finish_figure
from .sections.s16_dsnr_v1.section import vectors
from .sections.x11_dsnr_v1.section import comparison


def render_dsnr(work, entries, report, font_percent):
    records = {str(Path(r['path'])): r for r in report['recordings']}
    scores, tuning = {}, {}
    for entry in entries:
        sid = entry['job']['section']
        if sid in ('s05', 's16'):
            path = str(Path(entry['job']['recordings'][0]))
            if sid == 's05':
                tuning[path] = entry['record']['summary']
            else:
                scores[path] = entry
    if not scores:
        return dict(scored=0, reason='No S16 recordings')
    folder = work / DSNR_CATEGORY
    per_run = folder / 'runs'
    folder.mkdir(parents=True, exist_ok=True)
    include_runs = report.get('include_run_exports', False)
    if include_runs:
        per_run.mkdir(exist_ok=True)
    rows = []

    def save(fig, target):
        finish_figure(fig, font_percent)
        for ext in ('.png', '.pdf'):
            fig.savefig(str(target)+ext, dpi=180, bbox_inches='tight', facecolor='white')
        fig.clear()

    for i, (path, rec) in enumerate(records.items(), 1):
        entry = scores.get(path)
        if not entry or 'dsnr' not in entry['record']['summary']:
            continue
        record = entry['record']
        row = dict(record['summary'])
        row.pop('one_sentence_summary', None)
        stats = tuning.get(path, {})
        row.update(run_group=rec.get('run_group') or path, xdf=path,
                   tuned_channels=stats.get('significant_channels') if stats.get('tested') else None,
                   alpha=stats.get('alpha'))
        name = f"{i:03d}_{rec['date']}_{storage.slug(row['run'], 32)}"
        trials = []
        if include_runs and row['dsnr'] is not None:
            trials = storage.read_table(Path(entry['folder'])/record['tables']['dsnr_trials'], limit=row['trials'])
            if len(trials) != row['trials']:
                raise ValueError(f'Incomplete S16 trial table for {path}')
            storage.write_csv(per_run/(name+'.csv'), trials)
        if include_runs:
            save(vectors(row, trials), per_run/name)
            row['plot'] = f'runs/{name}.png'
        rows.append(row)
    if not rows:
        return dict(scored=0, reason='No S16 summaries')
    result = comparison(rows)
    names = ('01_all_runs', '02_time_LOWESS', '03_direction_tuned_channels', '04_signal_channels')
    for name, (_, fig) in zip(names, result.figures, strict=True):
        save(fig, folder/name)
    for name, table in result.tables.items():
        storage.write_csv(folder/(name+'.csv'), table)
    implant = config.IMPLANT_DATES.get(config.subject_id(records))
    daily = export_daily_trends(folder, result.tables['dsnr_runs'], save, implant)
    return dict(result.summary, category=DSNR_CATEGORY, method=result.methods[0],
                plots=[*names, *daily['views']], daily_lowess=daily)
