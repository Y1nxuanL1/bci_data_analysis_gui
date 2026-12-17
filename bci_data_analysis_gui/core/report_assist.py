"""Shared assistance fields for one-click report axes and daily settings."""
import json
import math
from pathlib import Path

from .. import config
from .catalog import day_folder, run_folder


STATE_FILES = ('bci_target_assist_history.jsonl', 'bci_target_assist_state.json')
LABELS = ('辅助模式', '初始辅助速度', '递减间隔', '单次递减比例', '辅助截止', '最终辅助速度')


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _final_speed(folder):
    # A disabled state can still carry the configured nonzero speed.
    for name in STATE_FILES:
        try:
            lines = (folder / name).read_text(encoding='utf-8-sig').splitlines()
        except (OSError, UnicodeError):
            continue
        records = reversed(lines) if name.endswith('.jsonl') else ['\n'.join(lines)]
        for line in records:
            try:
                state = json.loads(line)
            except ValueError:
                continue
            if not isinstance(state, dict):
                continue
            if state.get('active') is False:
                return '0'
            speed = state.get('assist_speed')
            if _number(speed):
                return f'{speed:g}'
    return '未记录'


def _details(row, online):
    key = row.get('run_key')
    if not key or row.get('online', online) is False:
        return None
    path = Path(key)
    folder = (run_folder(path) or path.parent) if path.is_file() else path
    day = day_folder(folder)
    if not day or len(day.name.replace('-', '')) != 8 or day.name.replace('-', '') < '20261208':
        return None
    if config.subject_id([folder / 'session.json']) != 'keaiduo':
        return None
    for path in (folder / 'task_config.json', folder / 'config/task_config.json'):
        try:
            control = json.loads(path.read_text(encoding='utf-8-sig')).get('CONTROL') or {}
            break
        except (OSError, ValueError):
            continue
    else:
        return None
    if control.get('BCI_ENABLED') is False:
        return None
    args = {k.removeprefix('BCI_TARGET_ASSIST_'): v for k, v in control.items()
            if k.startswith('BCI_TARGET_ASSIST_')}
    if args.get('ENABLED') is not True:
        return {'辅助模式': '关闭'} if args.get('ENABLED') is False else None

    def positive(key):
        v = args.get(key)
        return v if _number(v) and v > 0 else 0

    refit = args.get('DECAY_MODE') == 'refit'
    unit = 'R' if refit else 'B'
    rate = positive('DECAY_PER_REFIT' if refit else 'DECAY_PER_BLOCK')
    interval = 1 if refit else positive('DECAY_EVERY_BLOCKS') or 1
    limit = positive('UNTIL_REFIT' if refit else 'UNTIL_BLOCK')
    trials = positive('TRIALS')
    limits = [f'{v:g}{u}' for v, u in ((trials, 'T'), (limit, unit)) if v]
    speed = args.get('SPEED')
    result = {'辅助模式': '递减' if rate else '限次' if limits else '固定',
              '初始辅助速度': f'{speed:g}' if _number(speed) else '未记录',
              '最终辅助速度': _final_speed(folder)}
    if rate:
        result.update({'递减间隔': f'{interval:g}{unit}', '单次递减比例': f'{rate*100:g}%'})
    if limits:
        result['辅助截止'] = '/'.join(limits)
    return result


def assist_columns(rows, *, online=None):
    """Return only relevant fields. Keep the legacy speed on older runs in mixed tables."""
    details = [_details(row, online) for row in rows]
    if not any(details):
        return (), []
    fields = [key for key in LABELS if any(d and key in d for d in details)]
    if '初始辅助速度' not in fields and any(
            not d and row.get('online', online) is not False for row, d in zip(rows, details, strict=True)):
        fields.append('初始辅助速度')
    return fields, details


def assist_cells(fields, detail, legacy):
    if detail is None:
        detail = {'初始辅助速度': legacy}
    return [detail.get(field, '—') for field in fields]
