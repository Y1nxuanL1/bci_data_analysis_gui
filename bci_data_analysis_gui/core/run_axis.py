"""Configuration tables for report axes whose columns represent recordings."""
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import groupby
from pathlib import Path
import re

import numpy as np
from matplotlib.transforms import Bbox

from .report_assist import assist_cells, assist_columns


_recordings = ContextVar('report_run_axis_recordings', default=None)
_lag_by_run = ContextVar('report_run_axis_lag_by_run', default=None)
RUN_AXIS_VERSION = 'run-config-table-v4'
ONLINE_LAG_LABEL = '解码延迟'


@contextmanager
def report_run_axes(recordings, lag_by_run=None):
    token = _recordings.set({rec['label']: rec for rec in recordings})
    lag_token = _lag_by_run.set(lag_by_run)
    try:
        yield
    finally:
        _lag_by_run.reset(lag_token)
        _recordings.reset(token)


def enabled():
    return _recordings.get() is not None


def lag_cells(rows, *, online=None):
    values = _lag_by_run.get() or {}
    keys = [str(row.get('run_key')) for row in rows]
    if not any(key in values for key in keys):
        return []
    return [values.get(key, '-' if row.get('online', online) is False else '未记录')
            for row, key in zip(rows, keys)]


def recording_row(label):
    """Resolve a plot label back to its archived configuration when available."""
    from .crossday import single_line_recording_label

    base, _, count = label.partition(' · n=')
    records = _recordings.get() or {}
    record = records.get(base)
    if record is None:
        record = next((rec for key, rec in records.items()
                       if single_line_recording_label(key) == base), {})
    date, _, name = single_line_recording_label(base).partition(' · ')
    match = re.search(r'\brun-?(\d+)(?:-([a-z])(?=-|\s|$))?', name, re.I)
    run = str(int(match[1])) + (match[2] or '') if match else (name.rsplit(' · ', 1)[-1] or base)
    suffix = re.search(r' / ([a-z0-9]+)$', name)
    task = {'centerout': 'CO8', 'grid': 'Grid'}.get(record.get('task_mode'))
    if not task:
        task = next((task for task in ('Grid', 'CO8') if re.search(rf'\b{task}\b', name, re.I)), '—')
    online = record.get('online')
    if online is None:
        mode = re.search(r'\b(offline|online)\b', name, re.I)
        online = mode[1].lower() == 'online' if mode else None
    return dict(date=record.get('date', date), run=run, run_key=record.get('run_group'),
                task=task, online=online, count=count, fragment=suffix[1] if suffix else '')


def run_columns(rows):
    # Reuse the configured values and units from the Grid report table.
    from ..sections.s13_online_behavior_v1.rolling_bps import _grid_config_cells

    fields = ['日期', '实验编号', '任务', '控制方式', '光标速度', '脑控速度',
              '停留时间', '下一目标', '邻近目标', '辅助速度']
    labels, details = assist_columns(rows) if enabled() else ((), [])
    if labels:
        fields[-1:] = labels
    optional = [('plot_id', '图编号'), ('count', '有效 trial'), ('fragment', '录制标识')]
    extra = [(key, label) for key, label in optional if any(row.get(key) not in (None, '') for row in rows)]
    fields.extend(label for _, label in extra)
    cells = []
    for index, row in enumerate(rows):
        run, cursor, bc, dwell, following, nearby, assist = _grid_config_cells(row)
        task = row.get('task', '—')
        online = row.get('online')
        control = '脑控' if online is True else '摇杆' if online is False else '—'
        if online is True and bc == '×0':
            # BCI speed 0 (CONTROL.BCI_ASSIST_ONLY or a zero scale): assist alone moves the cursor.
            control = '纯辅助'
        cells.append([run, task, control, cursor, bc if online is True else '—', dwell, following,
                      nearby, *(assist_cells(labels, details[index], assist) if labels else [assist]),
                      *(row.get(key) or '—' for key, _ in extra)])
    if lags := lag_cells(rows):
        fields.append(ONLINE_LAG_LABEL)
        for values, lag in zip(cells, lags):
            values.append(lag)
    return fields, cells


def draw_table(table, positions, rows, fields, cells):
    from ..sections.s13_online_behavior_v1.rolling_bps import _grid_date_label

    table.set_yticks(range(len(fields)), fields, fontsize=9)
    table.set_ylim(len(fields)-.5, -.5)
    table.tick_params(axis='both', length=0, labelbottom=False, pad=3)
    table.spines[:].set_visible(False)
    for y in range(len(fields)+1):
        table.axhline(y-.5, color='#dbe3eb', lw=.7)
    positions = np.asarray(positions, dtype=float)
    mid = (positions[:-1] + positions[1:]) / 2
    if len(mid):
        edges = np.r_[2*positions[0]-mid[0], mid, 2*positions[-1]-mid[-1]]
    else:
        edges = positions[0] + np.array([-.5, .5])
    boundaries = []
    for i, (date, group) in enumerate(groupby(enumerate(rows), key=lambda item: item[1]['date'])):
        indices = [index for index, _ in group]
        left, right = edges[indices[0]], edges[indices[-1]+1]
        table.axvspan(left, right, color=('#eaf1f7', '#f4f7fa')[i % 2], zorder=0, ec='none')
        display = _grid_date_label(date).replace('-', '.')
        table.text((left+right)/2, 0, display, ha='center', va='center', fontsize=10, fontweight='bold')
        if i:
            table.axvline(left, color='#a6b6c4', linestyle='--', lw=.85)
            boundaries.append(left)
    for position, values in zip(positions, cells):
        for y, value in enumerate(values, 1):
            table.text(position, y, value, ha='center', va='center', fontsize=9,
                       fontweight='bold' if y == 1 else 'normal')
    return boundaries


def table_axis(ax, positions, rows, *, columns=None):
    if not rows:
        return
    fields, cells = columns if columns is not None else run_columns(rows)
    figure = ax.figure
    # A panel in a grid may only have a fraction of the figure width.
    fraction = ax.get_position(original=True).width
    spacing = .48 if '辅助模式' in fields else .33
    width = max(figure.get_figwidth(), spacing * len(rows) / fraction)
    figure.set_figwidth(width)
    height = .19 * len(fields) / figure.get_figheight()
    gap = .12 / figure.get_figheight()
    table = ax.inset_axes([0, -1, 1, 1], zorder=5)

    def locate(_table, _renderer):
        box = ax.get_position()
        return Bbox.from_bounds(box.x0, box.y0-height-gap, box.width, height)

    table.set_axes_locator(locate)
    ax.tick_params(axis='x', labelbottom=False)
    ax.xaxis.label.set_visible(False)
    # Read the parent's final limits after plotting and manual xlim calls.
    table.sharex(ax)
    draw_table(table, positions, rows, fields, cells)
