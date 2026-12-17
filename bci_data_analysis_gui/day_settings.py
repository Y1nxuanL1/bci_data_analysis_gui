"""One-day experiment settings overview (试验设置一览) built from archived run folders.

Every run folder of the day is listed, including interrupted runs and runs below the
report trial threshold, so the table explains what was actually run that day.
"""
from __future__ import annotations

import csv
from datetime import datetime
import json
import math
from pathlib import Path
import re

from .core.catalog import RUN_PREFIX
from .core.run_config import naming_config
from .core.report_assist import assist_cells, assist_columns

TRIAL_THRESHOLD = 50
SETTINGS_TABLE_VERSION = 'day-settings-table-v3'
# 开始 / 结束 / 备注 always stay the last three columns.
WIDTHS = {'实验编号': .7, '任务': .85, '控制方式': .7, '光标速度': .7, '脑控速度': .7, '停留时间': .7,
          '下一目标': .7, '邻近目标': .7, '辅助速度': .7, 'Trial 成功/总数': 1.0, '成功率': .65,
          'BPS median': .8, 'BPS peak': .75, 'XDF': .5, '在线更新': .85, '初始解码器': 1.5,
          '开始': .75, '结束': .75, '备注': 5.2}
COLUMNS = tuple(WIDTHS)
# CO8 reports three BPS definitions; the table shows the Neuralink-style one.
BPS_KEY = {'grid': 'bps', 'centerout': 'neuralink_bps'}
# Recordings without a task, archived next to the run folders (e.g. 20261208/spontaneous).
REST_FOLDERS = {'spontaneous': '自发放电'}


def _read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}


def _trials(folder):
    try:
        with (folder / 'trials.csv').open(encoding='utf-8-sig', newline='') as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _multiplier(value, base):
    return f'×{value / base:.3g}' if _number(value) else '—'


def _switch(value):
    return 'On' if value is True else 'Off' if value is False else '—'


def _clock(text):
    try:
        return datetime.fromisoformat(text).strftime('%H:%M:%S')
    except (TypeError, ValueError):
        return '未记录'


def _manual_notes(*sources):
    """Free-text notes written by the experimenter: `notes` (str or list) or `description`."""
    notes = []
    for source in sources:
        value = source.get('notes', source.get('description'))
        notes.extend([value] if isinstance(value, str) else value if isinstance(value, list) else [])
    return [str(n).strip() for n in notes if str(n).strip()]


def xdf_span(path):
    """Header datetime and stream timestamps of an XDF, read from header and footer chunks only."""
    import xml.etree.ElementTree as ET

    start, first, last, streams = None, [], [], {}
    with open(path, 'rb') as handle:
        if handle.read(4) != b'XDF:':
            raise ValueError(f'不是 XDF 文件：{path}')
        while size_bytes := handle.read(1):
            length = int.from_bytes(handle.read(size_bytes[0]), 'little')
            tag = int.from_bytes(handle.read(2), 'little')
            if tag in (1, 2, 6):
                body = handle.read(length - 2)
                if tag != 1:
                    body = body[4:]  # stream id
                root = ET.fromstring(body.decode('utf-8', 'replace'))
                if tag == 1 and (text := root.findtext('datetime')):
                    start = datetime.strptime(text, '%Y-%m-%dT%H:%M:%S%z')
                elif tag == 2:
                    streams[root.findtext('name')] = root.findtext('type')
                elif tag == 6:
                    for key, out in (('first_timestamp', first), ('last_timestamp', last)):
                        try:
                            out.append(float(root.findtext(key)))
                        except (TypeError, ValueError):
                            pass
            else:
                handle.seek(length - 2, 1)
    duration = max(last) - min(first) if first and last else None
    return start, duration, streams


def _run_number(folder):
    match = RUN_PREFIX.match(folder.name)
    return str(int(match['number'])) + (match['part'] or '') if match else folder.name


def _recordings(info):
    return [str(r.get('original_xdf') or '') for r in info.get('recordings', [])]


def _initial_weights(session, config):
    """Recorded paths can refer to another computer. Only require a nonblank string."""
    recorded = session.get('decoder')
    path = recorded.get('weights_path') if isinstance(recorded, dict) else None
    if isinstance(path, str) and path.strip():
        return path.strip()
    decoder = config.get('REALTIME_DECODER') or {}
    paths = (decoder.get('ONLINE_UPDATE') or {}).get('INITIAL_WEIGHT_PATHS')
    model = decoder.get('ACTIVE_MODEL') or ''
    if isinstance(paths, dict) and model:
        path = paths.get(model.upper()) or paths.get(model)
        if isinstance(path, str):
            return path.strip()
    return ''


def _decoder_source(path, folder, day_runs, data_root):
    """Translate the initial-weight path to the run folder that produced it, when resolvable."""
    if not path:
        return '-', ''
    text = str(path).replace('\\', '/')
    # Refit saved by a session's online update: .../<session>/online_update/<stamp>/refit_models/.../online_update_NNNN_*.pkl
    if match := re.search(r'/([a-z-]+task_sub-[^/]+_(\d{8})-\d{6})/online_update/.*online_update_(\d{4})_', text):
        session, date, refit = match[1], match[2], int(match[3])
        for info_path in (data_root / date).glob('run-*/session_info.json'):
            if session in [_read(info_path).get('session'), *_read(info_path).get('previous_run_folders', [])]:
                return f'{date[4:6]}.{date[6:]} run-{_run_number(info_path.parent)} 第{refit}次更新', ''
        return f'{session} 第{refit}次更新', ''
    parts = text.rstrip('/').split('/')
    name = parts[-2] if len(parts) > 1 and text.endswith('.pkl') else parts[-1]
    # exp<N>_..._refit<NNNN>: refit NNNN of the online update in run folder N of the same day.
    if match := re.search(r'exp(\d+)_.*refit(\d+)', name):
        number, refit = int(match[1]), int(match[2])
        source = next((f for f in day_runs if RUN_PREFIX.match(f.name) and int(RUN_PREFIX.match(f.name)['number']) == number), None)
        if source and any(source.glob(f'online_update/*/refit_models/*/online_update_{refit:04d}_*.pkl')):
            return f'run-{number} 第{refit}次更新', ''
        return name, '初始解码器来源未核对'
    # <date>_sub-x_<task>_runNNN_*: trained on original XDF run NNN (acquisition numbering).
    if match := re.search(r'_run(\d{3})_', name):
        original = f'run-{match[1]}_eeg'
        # The weights existed before the first run that loaded them, so the source precedes that run.
        def uses_weights(f):
            config = _read(f / 'task_config.json') or _read(f / 'config/task_config.json')
            return _initial_weights(_read(f / 'session.json'), config).replace('\\', '/') == text

        first = next((f for f in day_runs if uses_weights(f)), folder)
        started = _read(first / 'session.json').get('started_at', '')
        candidates = [f for f in day_runs if f != folder
                      and _read(f / 'session.json').get('started_at', '') < started
                      and any(original in x for x in _recordings(_read(f / 'session_info.json')))]
        if candidates:
            source = candidates[-1]
            exact = any(x.endswith(f'{original}.xdf') for x in _recordings(_read(source / 'session_info.json')))
            return f'run-{_run_number(source)}', '' if exact else f'初始解码器来源由原始 XDF {original} 推断'
        return name, '初始解码器来源未核对'
    return name, '初始解码器来源未核对'


def _behavior(folder, mode):
    """Success rate and rolling BPS with the one-click report's CSV behavior computation."""
    # The report's own (private) per-run computation, so the table matches report BPS exactly.
    from .report_behavior import _compute_run_behavior, bundle_files

    files = bundle_files(folder, mode)
    if not files:
        return {}
    if mode == 'grid' and (folder / 'task_config.json').is_file():
        files['task_config'] = folder / 'task_config.json'
    date = folder.parent.name
    data = _compute_run_behavior(files, mode, f'{date} {folder.name}', date, folder)
    key = BPS_KEY[mode]
    return dict(success=data['metric']['success_pct'], median=data['daily'][f'{key}_median'],
                peak=data['daily'][f'{key}_peak'])


def _fmt(value, pattern):
    return pattern.format(value) if _number(value) else '—'


def run_row(folder, day_runs, data_root):
    config = _read(folder / 'task_config.json') or _read(folder / 'config/task_config.json')
    session = _read(folder / 'session.json')
    info = _read(folder / 'session_info.json')
    trials = _trials(folder)
    fields = naming_config(config)
    match = RUN_PREFIX.match(folder.name)
    task_key = (session.get('task_mode') or config.get('TASK_INFO', {}).get('TASK_MODE') or '').lower()
    task = {'centerout': 'CO8', 'grid': 'Grid'}.get(task_key, match['task'] if match else '未记录')
    grid = task == 'Grid'
    if grid and fields['grid_rows'] and fields['grid_cols']:
        task = f"Grid {fields['grid_rows']}×{fields['grid_cols']}"
    online = (match['mode'].lower() == 'online') if match else bool(config.get('CONTROL', {}).get('BCI_ENABLED'))
    decoder = config.get('REALTIME_DECODER') or {}
    decoder_on = decoder.get('ENABLED')
    update = decoder.get('ONLINE_UPDATE') or {}
    scale = fields['bci_velocity_scale']
    assist_on = fields['bci_target_assist_enabled'] is True
    pure_assist = online and assist_on and (decoder_on is False or scale == 0)
    control = ('纯辅助' if pure_assist else '脑控') if online else '摇杆'
    if not online:
        assist = '-'
    elif assist_on and _number(fields['bci_target_assist_speed']):
        assist = f"{fields['bci_target_assist_speed']:g}"
    else:
        assist = _switch(fields['bci_target_assist_enabled'])
    nearby, radius = fields['nearby_assist'], fields['nearby_radius']
    nearby = (f'{2*radius+1}×{2*radius+1}' if nearby is True and radius in (1, 2, 3) else _switch(nearby)) if grid else '—'
    dwell = fields['dwell_s']
    acquired = sum(t.get('outcome') == 'acquired' for t in trials)
    blocks = len({t.get('block_num') for t in trials})
    planned = (config.get('GRID_TASK' if grid else 'CENTER_OUT_TASK', {}).get('NUM_BLOCKS'))
    xdf = (folder / 'xdf').is_dir() and any((folder / 'xdf').glob('*.xdf'))
    notes = []
    if session.get('status') == 'interrupted':
        notes.append(f'中断（{blocks}/{planned} block）' if planned else '中断')
    elif planned:
        notes.append(f'完整 {planned} block' if blocks >= planned else f'{blocks}/{planned} block')
    if len(trials) < TRIAL_THRESHOLD:
        notes.append(f'<{TRIAL_THRESHOLD} trial')
    if not xdf:
        notes.append('无神经数据')
    if pure_assist:
        notes.append('解码器关闭，光标由辅助驱动')
    if online and not pure_assist and update.get('ENABLED') is False:
        notes.append('固定解码器')
    try:
        metric = _behavior(folder, task_key) if trials and task_key in BPS_KEY else {}
    except (KeyError, ValueError, OSError, TypeError, csv.Error) as exc:
        metric = {}
        notes.append(f'BPS 无法计算（{exc}）')
    if any('_session-' in x for x in _recordings(info)):
        notes.append('XDF 由多会话录制拆分')
    if online and not pure_assist:
        model = (decoder.get('ACTIVE_MODEL') or '').upper()
        per = ((update.get('MODELS') or {}).get(model) or {}).get('BLOCKS_PER_UPDATE')
        refit = f'每{per} block' if update.get('ENABLED') and per else _switch(update.get('ENABLED'))
        weights = _initial_weights(session, config)
        source, source_note = _decoder_source(weights, folder, day_runs, data_root)
        if source == '-':
            source = '未记录'
        if source_note:
            notes.append(source_note)
    else:
        refit, source = '-', '-'
    return {
        '实验编号': _run_number(folder), '任务': task, '控制方式': control,
        '光标速度': _multiplier(fields['joystick_gain'], .012),
        '脑控速度': _multiplier(scale, 1.) if online else '—',
        '停留时间': f'{dwell:g}' if _number(dwell) else '—',
        '下一目标': _switch(fields['preview_next_target']) if grid else '—', '邻近目标': nearby, '辅助速度': assist,
        '开始': _clock(session.get('started_at')), '结束': _clock(session.get('ended_at')),
        '_start': session.get('started_at', ''),
        'Trial 成功/总数': f'{acquired}/{len(trials)}', '成功率': _fmt(metric.get('success'), '{:.0f}%'),
        'BPS median': _fmt(metric.get('median'), '{:.2f}'), 'BPS peak': _fmt(metric.get('peak'), '{:.2f}'), 'XDF': '有' if xdf else '无',
        '在线更新': refit, '初始解码器': source, '备注': '；'.join([*_manual_notes(info), *notes]),
        '_flag': len(trials) < TRIAL_THRESHOLD, '_folder': str(folder),
    }


def rest_row(path, kind):
    sidecar = _read(path.with_name(path.name + '.json'))
    start, duration, streams = xdf_span(path)
    if start is None and sidecar.get('recording_started_at'):
        start = datetime.fromisoformat(sidecar['recording_started_at'])
    end = start.timestamp() + duration if start is not None and duration is not None else None
    end = datetime.fromtimestamp(end, start.tzinfo) if end is not None else None
    notes = [*_manual_notes(sidecar)]
    if duration is not None:
        notes.append(f'时长 {duration / 60:.1f} min')
    if not streams:
        notes.append('无数据流')
    elif not any('event' in name.lower() for name in streams):
        notes.append(f'仅 {len(streams)} 个神经数据流，无任务事件')
    blank = dict.fromkeys(COLUMNS, '—')
    return {**blank, '实验编号': '静息', '任务': '-', '控制方式': '无任务', '辅助速度': '-',
            '开始': start.strftime('%H:%M:%S') if start else '未记录', '结束': end.strftime('%H:%M:%S') if end else '未记录',
            'Trial 成功/总数': '-', '成功率': '-', 'BPS median': '-', 'BPS peak': '-', 'XDF': '有', '在线更新': '-', '初始解码器': '-', '备注': '；'.join(notes),
            '_start': start.replace(tzinfo=None).isoformat() if start else '', '_flag': False, '_rest': True,
            '_folder': str(path)}


def day_rows(day_folder, data_root=None):
    day_folder = Path(day_folder)
    data_root = Path(data_root) if data_root else day_folder.parent
    runs = sorted(f for f in day_folder.iterdir() if f.is_dir() and RUN_PREFIX.match(f.name))
    rows = [run_row(folder, runs, data_root) for folder in runs]
    for name, kind in REST_FOLDERS.items():
        rows += [rest_row(path, kind) for path in sorted((day_folder / name).glob('*.xdf'))]
    # Chronological; runs keep their folder order when start times are missing.
    order = {id(row): i for i, row in enumerate(rows)}
    return sorted(rows, key=lambda r: (r['_start'] or '9', order[id(r)]))


def _report_columns(rows):
    inputs = [dict(run_key=r['_folder'], online=r['控制方式'] in ('脑控', '纯辅助')) for r in rows]
    labels, details = assist_columns(inputs)
    if not labels:
        return COLUMNS
    for row, detail in zip(rows, details, strict=True):
        row.update(zip(labels, assist_cells(labels, detail, row['辅助速度']), strict=True))
    i = COLUMNS.index('辅助速度')
    return (*COLUMNS[:i], *labels, *COLUMNS[i+1:])


def settings_figure(rows, title, columns=COLUMNS):
    from matplotlib.figure import Figure

    widths = [WIDTHS.get(c, max(.8, .16 * len(c))) for c in columns]
    # Model directory names can be much longer than a resolved run number.
    col = columns.index('初始解码器')
    widths[col] = max([widths[col]] + [.1 * len(row['初始解码器']) for row in rows])
    fig = Figure(figsize=(sum(widths) + .4, 1.12 + .3 * (len(rows) + 1)), dpi=100)
    ax = fig.add_axes([.01, .5 / fig.get_figheight(), .98, (.3 * (len(rows) + 1)) / fig.get_figheight()])
    ax.axis('off')
    cells = [[row[c] for c in columns] for row in rows]
    table = ax.table(cellText=cells, colLabels=columns, colWidths=[w / sum(widths) for w in widths],
                     loc='upper center', cellLoc='center', bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor('#dbe3eb')
        if r == 0:
            cell.set_facecolor('#eaf1f7')
            cell.set_text_props(fontweight='bold')
        elif rows[r - 1].get('_rest'):
            cell.set_facecolor('white')
        elif rows[r - 1]['_flag']:
            cell.set_facecolor('#fdecea')
        else:
            cell.set_facecolor('#e6eef9' if rows[r - 1]['控制方式'] == '摇杆' else '#e8f4ea')
        if c == len(columns) - 1 and r:
            cell.set_text_props(ha='left')
            cell.PAD = .02
    fig.text(.01, 1 - .12 / fig.get_figheight(), title, ha='left', va='top', fontsize=14, fontweight='bold')
    legend = (f'≥{TRIAL_THRESHOLD} trial（按 trials.csv 总行数）：蓝底 摇杆，绿底 脑控 / 纯辅助；红底：<{TRIAL_THRESHOLD} trial；白底：静息录制；有无神经数据见 XDF 列',
              '光标速度 = POS_SCALE_FACTOR / 0.012；成功率含超时；BPS 为 60 s 活动时间滚动窗口、trial 完成时采样'
              '（Grid: C·log₂N/T；CO8: Neuralink-style），与一键报告一致')
    if '辅助模式' in columns:
        legend = (*legend[:-1], legend[-1] + '。辅助速度单位为 px/s，T 表示 trial，B 表示 block，R 表示 refit，递减比例以初始速度为基准，最终速度取末次记录。')
    for i, line in enumerate(legend):
        fig.text(.01, (.3 - .18 * i) / fig.get_figheight(), line, ha='left', va='center', fontsize=9, color='#55534e')
    return fig


def export_day_settings(day_folder, destination, *, data_root=None, prefix='X00_00_Day_Settings', name=None, report=False):
    """name: file stem (default <prefix>_<day folder name>)."""
    from .core import style

    style.apply()
    day_folder, destination = Path(day_folder), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    from .sections.s13_online_behavior_v1 import rolling_bps

    with rolling_bps.report_sampling():
        rows = day_rows(day_folder, data_root)
    columns = _report_columns(rows) if report else COLUMNS
    date = day_folder.name
    stem = destination / (name or f'{prefix}_{date}')
    with stem.with_suffix('.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=[*columns, '数据文件夹'])
        writer.writeheader()
        for row in rows:
            writer.writerow({**{c: row[c] for c in columns}, '数据文件夹': row['_folder']})
    rest = sum(bool(row.get('_rest')) for row in rows)
    count = f'{len(rows) - rest} runs' + (f' + {rest} 静息录制' if rest else '')
    fig = settings_figure(rows, f'{date[:4]}.{date[4:6]}.{date[6:]} 试验设置一览 · {count}', columns)
    fig.savefig(stem.with_suffix('.png'), dpi=200, bbox_inches='tight', facecolor='white')
    return rows, [stem.with_suffix('.png'), stem.with_suffix('.csv')]
