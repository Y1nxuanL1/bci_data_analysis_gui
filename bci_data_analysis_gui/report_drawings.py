"""单日图: per-day and per-run figures below the one-click report figures.

Drawn only with 导出每个 run 的图, from results the report has already computed (no XDF is
read again), into report/individual_runs/绘图/<report category>/. File names carry the date
(YYYY-MM-DD) and, for per-run figures, the run folder name; only 06/07 use by_runs/ and
by_days/ subfolders. A figure is redrawn only when its inputs or the drawing code change.
"""
from collections import defaultdict
import io
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np

from . import storage
from .report_layout import CATEGORIES, SPATIAL_CATEGORIES

DRAWING = '绘图'
BY_RUNS = 'by_runs'
BY_DAYS = 'by_days'
FORMAT = 'daily-drawings-v1'
DPI = 220
_CODE = ('report_drawings.py', 'report_bga.py', 'report_spatial.py', 'report_extra_figures.py',
         'day_settings.py', 'core/report_assist.py', 'core/style.py', 'core/run_axis.py',
         'sections/x01_channel_stability_v1/section.py', 'sections/x02_transmission_stability_v1/section.py')


class Drawings:
    """绘图/<category>/[sub/]<name>.png with an input index, so reports only fill gaps."""

    def __init__(self, pool_root, font_percent, *, refresh=False):
        from .report_run_pool import dependencies

        self.root = Path(pool_root).resolve() / DRAWING
        self.font_percent, self.refresh = font_percent, refresh
        self.index_path = self.root / '_meta' / 'index.json'
        try:
            self.index = json.loads(self.index_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            self.index = {}
        package = Path(__file__).parent
        self.code = dependencies(*(package / name for name in _CODE))
        self.drawn, self.reused, self.failures = [], [], []

    def target(self, category, name, sub=None):
        return self.root / category / (sub or '') / name

    def draw(self, category, name, inputs, render, *, sub=None, companions=()):
        """render(path) writes the PNG; skipped when the file exists with the same inputs."""
        path = self.target(category, name, sub)
        key = path.relative_to(self.root).as_posix()
        digest = storage.fingerprint(dict(format=FORMAT, code=self.code, inputs=storage.jsonable(inputs)))
        outputs = [path, *(path.with_suffix(suffix) for suffix in companions)]
        if (not self.refresh and self.index.get(key) == digest
                and all(p.is_file() and p.stat().st_size for p in outputs)):
            self.reused.append(key)
            return path
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Write beside the originals. A locked CSV must not erase a good PNG.
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                render(Path(tmp) / path.name)
                for output in outputs:
                    staged = Path(tmp) / output.name
                    if not staged.is_file() or not staged.stat().st_size:
                        raise OSError(f'输出文件缺失或为空：{output}')
                for output in reversed(outputs):
                    os.replace(Path(tmp) / output.name, output)
        except Exception as exc:
            self.index.pop(key, None)
            self.failures.append(dict(stage='单日图', file=key, message=str(exc)))
            return None
        self.index[key] = digest
        self.drawn.append(key)
        return path

    def link(self, category, source, name=None):
        """Same figure as the report (e.g. 03 by-day comparisons), hard-linked when possible."""
        from .report_run_pool import link_file

        path = self.target(category, name or Path(source).name)
        link_file(source, path)
        self.drawn.append(path.relative_to(self.root).as_posix())
        return path

    def image(self, fig, *, fixed_size=None):
        """Finish one report figure and return it as an RGB image for compositing."""
        from PIL import Image
        from .core.style import finish_figure

        if fixed_size:
            positions = [ax.get_position().frozen() for ax in fig.axes]
        finish_figure(fig, self.font_percent)
        if fixed_size:
            # The report style can grow long run titles or compact the plot vertically.
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.textpath import TextToPath
            fig.set_dpi(DPI)
            fig.set_size_inches(*fixed_size)
            for ax, position in zip(fig.axes, positions):
                ax.set_position(position)
            title = fig._suptitle
            width = TextToPath().get_text_width_height_descent(
                title.get_text(), title.get_fontproperties(), False)[0]
            available = fixed_size[0] * 72 * .94
            if width > available:
                title.set_fontsize(title.get_fontsize() * available / width)
            # Render directly so the global savefig hook does not resize the title again.
            canvas = FigureCanvasAgg(fig)
            canvas.draw()
            image = Image.fromarray(np.asarray(canvas.buffer_rgba())).convert('RGB')
            fig.clear()
            return image
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=DPI, bbox_inches='tight', facecolor='white')
        fig.clear()
        buffer.seek(0)
        return Image.open(buffer).convert('RGB')

    def save(self, path, rows):
        """rows: list of image rows. Each row shares the smallest height; rows are centred."""
        from PIL import Image

        scaled = []
        for row in rows:
            height = min(image.height for image in row)
            scaled.append([image if image.height == height else
                           image.resize((round(image.width * height / image.height), height), Image.LANCZOS)
                           for image in row])
        width = max(sum(image.width for image in row) for row in scaled)
        canvas = Image.new('RGB', (width, sum(row[0].height for row in scaled)), 'white')
        top = 0
        for row in scaled:
            left = (width - sum(image.width for image in row)) // 2
            for image in row:
                canvas.paste(image, (left, top))
                left += image.width
            top += row[0].height
        canvas.save(path, dpi=(DPI, DPI))

    def manifest(self):
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.index_path.with_name('.index.json.tmp')
        temp.write_text(json.dumps(self.index, ensure_ascii=False, indent=1, sort_keys=True), encoding='utf-8')
        os.replace(temp, self.index_path)
        return dict(root=str(self.root), drawn=self.drawn, reused=len(self.reused), failures=self.failures,
                    layout=f'{DRAWING}/<category>/<YYYY-MM-DD>[_<run>]_<figure>.png; '
                           '02 uses BGA/ and direction-tune-number/; '
                           f'06/07 use {BY_RUNS}/ and {BY_DAYS}/')


def run_name(recording):
    """Run folder name of a report recording, or its label when it has no run folder."""
    from .core.catalog import run_folder

    folder = run_folder(Path(recording['path']))
    return folder.name if folder is not None else storage.slug(recording['label'], 80)


def _rows_by_run(recordings):
    runs = defaultdict(list)
    for recording in recordings:
        runs[(recording['date'], run_name(recording))].append(recording)
    return dict(sorted(runs.items()))


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _table(entry, key, *, figure=None):
    """A section table, or a figure data file (figure title, data name)."""
    record, folder = entry['record'], Path(entry['folder'])
    if figure is None:
        relative = record.get('tables', {}).get(key)
    else:
        relative = next((item.get('data_files', {}).get(key) for item in record['figures']
                         if item['title'] == figure), None)
    return storage.read_table(folder / relative, limit=10**7) if relative else []


# ------------------------------------------------------------------ 01
def day_settings(drawings, report, send):
    """试验设置一览 for every report day, from that day's archived run folders."""
    from .core.catalog import day_folder
    from .day_settings import export_day_settings

    paths = [r['path'] for r in report['recordings']]
    paths += report.get('offline_behavior_folders', []) + report.get('online_behavior_folders', [])
    days = sorted({folder for path in paths if (folder := day_folder(Path(path))) is not None},
                  key=lambda folder: folder.name.replace('-', ''))
    for day in days:
        date = day.name.replace('-', '')
        date = f'{date[:4]}-{date[4:6]}-{date[6:]}'
        files = sorted((p.relative_to(day).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                       for p in day.rglob('*') if p.is_file() and p.suffix.lower() in ('.json', '.jsonl', '.csv', '.ini'))
        send('message', message=f'单日图 · 试验设置一览 {date}')
        drawings.draw(CATEGORIES[0], f'{date}_Day_Settings.png', dict(day=str(day), files=files),
                      lambda path: export_day_settings(day, path.parent, data_root=day.parent, name=path.stem, report=True),
                      companions=('.csv',))


# ------------------------------------------------------------------ 02
def channel_runs(drawings, x01, report, layout, send):
    """Per run: BGA + Shank channel states, and electrode activity + both electrode maps."""
    from .report_bga import bga_figure, shank_figure
    from .sections.x01_channel_stability_v1.section import SECTION as X01

    electrodes = _table(x01, 'electrodes')
    tuning = {row['session']: row for row in _table(x01, 'direction_tuning_by_session')}
    configs = {row['recording']: row for row in _table(
        x01, 'config_changes', figure='Electrode Maps by Session - physical')}
    if not electrodes:
        return
    columns = set(electrodes[0])
    for (date, run), recordings in _rows_by_run(report['recordings']).items():
        recordings = [r for r in recordings if f'{r["label"]}_max' in columns]
        if not recordings:
            continue
        labels = [r['label'] for r in recordings]
        mats = {key: np.array([[_number(row[f'{label}_{field}']) for row in electrodes] for label in labels])
                for key, field in (('max', 'max'), ('sat', 'sat'), ('rate', 'rate_hz'))}
        values = np.fmax.reduce(mats['max'], axis=0)
        status = 'ok' if np.isfinite(values).any() else 'unavailable'
        send('message', message=f'单日图 · 通道稳定性 {date} {run}')

        def bga(path, values=values, date=date, run=run, status=status):
            drawings.save(path, [[drawings.image(bga_figure(layout, values, date, run, status)),
                                  drawings.image(shank_figure(layout, values, run, status))]])

        drawings.draw(CATEGORIES[1], f'{date}_{run}_BGA_Shank.png',
                      dict(values=values, run=run, status=status, layout=layout['source']), bga, sub='BGA')
        rows = []
        for label in labels:
            row = dict(tuning.get(label) or dict(session=label, date=date))
            for key in ('active', 'direction_tuned', 'success_pct_mean', 'success_pct_q1', 'success_pct_q3'):
                row[key] = _number(row.get(key))
            row['transmitted'] = int(_number(row.get('transmitted')) if row.get('transmitted') else
                                     np.isfinite(mats['max'][labels.index(label)]).sum())
            rows.append(row)
        changes = [dict(config_changed=configs.get(r['key'], {}).get('config_changed') == 'True',
                        unverified_change=configs.get(r['key'], {}).get('unverified_change') == 'True')
                   for r in recordings]
        params = dict(map_quantity='max_code')

        def activity(path, rows=rows, mats=mats, labels=labels, changes=changes):
            maps = []
            for kind, grid in (('physical', layout), ('default', None)):
                fig = X01.maps(grid, mats, labels, params, changes)
                fig.suptitle(f'Electrode Maps - {kind}', y=.995, fontsize=11)
                maps.append(drawings.image(fig))
            drawings.save(path, [[drawings.image(X01.activity(rows))], maps])

        drawings.draw(CATEGORIES[1], f'{date}_{run}_Electrode_Activity_and_Maps.png',
                      dict(rows=rows, mats=mats, labels=labels, changes=changes, layout=layout['source']),
                      activity, sub='direction-tune-number')


# ------------------------------------------------------------------ 03
def comparison_days(drawings, work, comparison):
    for relative in comparison.get('by_day_pngs', []):
        drawings.link(CATEGORIES[2], Path(work) / relative)


# ------------------------------------------------------------------ 04
def transmission_days(drawings, x02, send):
    from .sections.x02_transmission_stability_v1.section import transmission_figure

    threshold = float(x02['job'].get('params', {}).get('gap_threshold', .15))
    days = defaultdict(list)
    for row in _table(x02, 'session_transmission'):
        row = dict(row, fpga_frame_lost_rate=_number(row.get('fpga_frame_lost_rate')),
                   long_receive_gap_time_fraction=_number(row.get('long_receive_gap_time_fraction')))
        days[row['date']].append(row)
    for date, rows in sorted(days.items()):
        send('message', message=f'单日图 · 通讯稳定性 {date}')

        def render(path, rows=rows, date=date):
            fig, _ = transmission_figure(rows, threshold)
            fig.suptitle(f'{date} · ' + fig._suptitle.get_text())
            drawings.save(path, [[drawings.image(fig)]])

        drawings.draw(CATEGORIES[3], f'{date}_Transmission_quality.png', dict(rows=rows, threshold=threshold),
                      render)


# ------------------------------------------------------------------ 05
def velocity_days(drawings, entries, report, send):
    """Vel-KF held-out X / Y R² of each run of a day (same run filter as the report)."""
    from .report_extra_figures import _run_velocity_rows, _velocity_trend
    from .reporting import velocity_summary_entries

    offline = velocity_summary_entries([entry for entry in entries if entry['job']['section'] == 's10'])
    days = defaultdict(list)
    for row in _run_velocity_rows(offline, {str(Path(r['path'])): r for r in report['recordings']}):
        days[row['date']].append(row)
    series = [('velocity_kf_x', 'X R²'), ('velocity_kf_y', 'Y R²')]
    for date, rows in sorted(days.items()):
        send('message', message=f'单日图 · 离线解码 {date}')

        def render(path, rows=rows, date=date):
            drawings.save(path, [[drawings.image(_velocity_trend(
                rows, series, daily=False, title=f'{date} · Vel-KF velocity R² by run'))]])

        drawings.draw(CATEGORIES[4], f'{date}_Vel_KF_R2.png', dict(rows=rows), render)


# ------------------------------------------------------------------ 06 / 07
def spatial(drawings, layout, depths, runs, daily, weight_unit, send):
    """runs: (sid, recording, rows, label); daily: (sid, date) → (statistics, run count).

    Electrode layout (8 shanks × electrode #). 06: tuned 0 / 1 per run and the daily mean;
    07: vx / vy / norm weighting side by side per run and the daily mean."""
    from matplotlib.ticker import MaxNLocator
    from .report_spatial import is_true, sites_figure

    def upper(*arrays):
        finite = np.concatenate([np.ravel(a) for a in arrays])
        finite = finite[np.isfinite(finite)]
        top = float(finite.max()) if finite.size else 0.
        return float(MaxNLocator(nbins=6).tick_values(0, top)[-1]) if top > 0 else 1.

    panel_size = (10, 11.69)

    def panel(values, title, **kwargs):
        fig = sites_figure(layout, depths, values, title, depth=False, **kwargs)
        return drawings.image(fig, fixed_size=panel_size)

    def tuning(path, values, title, **kwargs):
        image = panel(values, f'S05 direction tuning · {title}', **kwargs)
        drawings.save(path, [[image]])

    def weighting(path, vectors, title):
        limits = (0, upper(*vectors))
        drawings.save(path, [[panel(values, f'{k} weighting · {title}', limits=limits, unit=weight_unit)
                              for k, values in zip(('vx', 'vy', 'norm'), vectors)]])

    per_run = defaultdict(int)
    for sid, recording, _, _ in runs:
        per_run[(sid, recording['date'], run_name(recording))] += 1
    for sid, recording, rows, label in runs:
        date, run = recording['date'], run_name(recording)
        stem = f'_{Path(recording["path"]).stem}' if per_run[(sid, date, run)] > 1 else ''
        send('message', message=f'单日图 · {sid.upper()} {date} {run}')
        if sid == 's05':
            values = np.full(1024, np.nan)
            for r in rows:
                values[r['channel_0based']] = r['tuning'] if is_true(r.get('tested', True)) else np.nan
            drawings.draw(SPATIAL_CATEGORIES[0], f'{date}_{run}{stem}_S05_tuning.png', dict(values=values, label=label),
                          lambda path: tuning(path, values, label, tuning='run'), sub=BY_RUNS)
        else:
            vectors = []
            for k in ('vx', 'vy', 'norm'):
                values = np.full(1024, np.nan)
                for r in rows:
                    if is_true(r.get('transmitted', True)):
                        values[r['channel_0based']] = r[k]
                vectors.append(values)
            drawings.draw(SPATIAL_CATEGORIES[1], f'{date}_{run}{stem}_S14_weighting.png',
                          dict(vectors=vectors, label=label, unit=weight_unit),
                          lambda path, vectors=vectors, label=label: weighting(path, vectors, label), sub=BY_RUNS)
    for (sid, date), (stats, count) in sorted(daily.items()):
        title = f'{date} · mean over {count} runs'
        if sid == 's05':
            values = stats['mean'][:, 0]
            drawings.draw(SPATIAL_CATEGORIES[0], f'{date}_S05_tuning_mean.png', dict(values=values, title=title),
                          lambda path: tuning(path, values, title, unit='Fraction of tested runs with tuning'),
                          sub=BY_DAYS)
        else:
            vectors = [stats['mean'][:, j] for j in range(3)]
            drawings.draw(SPATIAL_CATEGORIES[1], f'{date}_S14_weighting_mean.png',
                          dict(vectors=vectors, title=title, unit=weight_unit),
                          lambda path, vectors=vectors, title=title: weighting(path, vectors, title), sub=BY_DAYS)


def render_drawings(drawings, work, report, entries, manifest, send):
    """01–05 (06/07 are drawn by render_report_spatial). 01 last: it applies the global style."""
    from . import config as C
    from .core.channels import read_layout

    find = lambda sid: next((entry for entry in entries if entry['job']['section'] == sid), None)
    steps = []
    if report['recordings']:
        layout = read_layout(report.get('layout_path') or C.DEFAULT_LAYOUT_XLSX)
        if x01 := find('x01'):
            steps.append(('通道稳定性', lambda: channel_runs(drawings, x01, report, layout, send)))
        if x02 := find('x02'):
            steps.append(('通讯稳定性', lambda: transmission_days(drawings, x02, send)))
        steps.append(('离线解码', lambda: velocity_days(drawings, entries, report, send)))
    steps.append(('BPS/TTT', lambda: comparison_days(drawings, work, manifest.get('control_comparison', {}))))
    steps.append(('试验设置一览', lambda: day_settings(drawings, report, send)))
    for title, step in steps:
        try:
            step()
        except Exception as exc:
            drawings.failures.append(dict(stage=f'单日图 · {title}', message=str(exc)))
    return drawings.manifest()
