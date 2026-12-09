"""Apply the run-first archive naming rules to a keaiduo/hanhuo data root.

Dry run by default; pass --apply to execute. Rules (README「Keaiduo 命名与配置审计」):
  * run folder: run-NNN[-x]-任务-online/offline-<config tags>[-notes]; existing numbers kept,
    unnumbered CursorTasks sessions take free numbers in session start-time order;
    sessions without task_config are named from session.json with the `startup` note.
  * XDF: <run>/xdf/rec-NNN[-early|startup|aux]-spike|lfp.xdf
  * logs: <run>/logs/<run名>--<原日志文件名>
  * session_info.json (keaiduo-session-v1) records the current paths; originals kept.
  * .xdf_name_map.json at the data root keeps each short XDF's previous identity.
No file content is modified except session_info.json and the sidecar map.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bci_data_analysis_gui.core.archive_names import ALIAS_FILE
from bci_data_analysis_gui.core.catalog import RUN_PREFIX, _run_label, format_run_name
from bci_data_analysis_gui.core.run_config import config_tags, configured_run_name
from bci_data_analysis_gui.core.xdf_io import read_headers
from bci_data_analysis_gui.core.xdf_split import digest

SEGMENTS = ('early', 'startup', 'aux')


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}


def config_of(folder):
    path = next((p for p in (folder / 'task_config.json', folder / 'config/task_config.json') if p.is_file()), None)
    return read_json(path) if path else {}


def headers(path):
    try:
        return read_headers(path)
    except (OSError, ValueError, SyntaxError):
        return []


def signal_of(path):
    if re.search(r'lfp', path.name, re.I):
        return 'lfp'
    names = {h.findtext('name') or '' for h in headers(path)}
    if any('lfp' in n.lower() for n in names) and 'spike_counts' not in names:
        return 'lfp'
    return 'spike'


def sessions_in(path):
    return sorted({h.findtext('desc/session_name') for h in headers(path)} - {None, ''})


def candidate_folders(day):
    out = []
    for p in sorted(day.iterdir()):
        if not p.is_dir() or p.name.startswith('session-'):
            continue
        if RUN_PREFIX.match(p.name) or (p / 'session.json').is_file() or config_of(p):
            out.append(p)
    return out


def plan_day(day):
    folders = candidate_folders(day)
    reserved = {int(m['number']) for p in folders if (m := RUN_PREFIX.match(p.name))}
    free = (i for i in range(1, 1000) if i not in reserved)
    unnumbered = sorted((p for p in folders if not RUN_PREFIX.match(p.name)),
                        key=lambda p: (read_json(p / 'session.json').get('started_at') or p.name, p.name))
    rows = []
    for p in folders:
        if m := RUN_PREFIX.match(p.name):
            new = configured_run_name(p, m['number'], m['task'], m['mode'], part=m['part'])
            rows.append(dict(folder=p, new=new, mode=m['mode'].lower(), task=m['task'], number=m['number']))
    for p in unnumbered:
        meta, cfg = read_json(p / 'session.json'), config_of(p)
        task = {'grid': 'Grid', 'centerout': 'CO8'}.get(meta.get('task_mode'))
        control = cfg.get('CONTROL', {})
        number = next(free)
        if task and isinstance(control.get('BCI_ENABLED'), bool):
            online = control['BCI_ENABLED']
            new = format_run_name(number, task, 'online' if online else 'offline', config_tags(cfg, task, online))
        else:
            experiment = str(meta.get('config', {}).get('experiment', ''))
            online = None if not experiment else ('joystick' not in experiment and 'bci' in experiment)
            if task is None or online is None:
                rows.append(dict(folder=p, new=None, error='task or control mode unknown'))
                continue
            new = format_run_name(number, task, 'online' if online else 'offline', ['startup'])
        rows.append(dict(folder=p, new=new, mode='online' if online else 'offline', task=task, number=f'{number:03d}'))
    names = [r['new'].casefold() for r in rows if r.get('new')]
    others = {p.name.casefold() for p in day.iterdir()} - {r['folder'].name.casefold() for r in rows}
    for r in rows:
        if r.get('new') and (names.count(r['new'].casefold()) > 1 or r['new'].casefold() in others):
            r['error'] = 'name collision'
    return rows


def plan_folder(row, root):
    """XDF and log moves inside one run folder, relative to the folder."""
    folder, new = row['folder'], row['new']
    xdfs = sorted(folder.rglob('*.xdf'))
    moves, notes = [], []
    by_name = {}
    for x in xdfs:
        by_name.setdefault(x.name, []).append(x)
    used = set()
    seq = 0
    for x in xdfs:
        rel = x.relative_to(folder)
        if x.parent != folder / 'xdf' and (folder / 'xdf' / x.name).is_file() and \
                digest(folder / 'xdf' / x.name) == digest(x):
            moves.append(dict(kind='duplicate', old=rel.as_posix(), new=None))
            continue
        if x.parent not in (folder, folder / 'xdf'):
            notes.append(f'nested XDF left in place: {rel.as_posix()}')
            continue
        sessions = sessions_in(x)
        if not headers(x):
            notes.append(f'unreadable XDF header (named spike by default): {rel.as_posix()}')
        if len(sessions) > 1:
            message = f'multi-session XDF {rel.as_posix()}: {sessions}'
            if RUN_PREFIX.match(folder.name):
                notes.append(message + ' (pre-existing archive, left unsplit)')
            else:
                row['error'] = message
        m = re.search(r'(?:^|-)rec-(\d{3,})-(?:([a-z]+)-)?(spike|lfp)\.xdf$', x.name, re.I)
        number = int(m[1]) if m else None
        segment = (m[2] or '').lower() if m else ''
        if number is None or number in used:
            seq = max(used | {seq}) + 1
            number = seq
        used.add(number)
        target = f'rec-{number:03d}' + (f'-{segment}' if segment in SEGMENTS else '') + f'-{signal_of(x)}.xdf'
        moves.append(dict(kind='xdf', old=rel.as_posix(), new=f'xdf/{target}', segment=segment or 'main',
                          sessions=sessions, dropped_segment=segment if segment and segment not in SEGMENTS else ''))
    logs = folder / 'logs'
    if logs.is_dir():
        for f in sorted(p for p in logs.rglob('*') if p.is_file()):
            original = f.name.split('--', 1)[1] if f.name.startswith('run-') and '--' in f.name else f.name
            target = f'{new}--{original}'
            if target != f.name:
                moves.append(dict(kind='log', old=f.relative_to(folder).as_posix(),
                                  new=f.with_name(target).relative_to(folder).as_posix()))
    row['moves'], row['notes'] = moves, notes
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True, help='duplicates are moved here, outside the data root')
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = args.data.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = []
    for day in sorted(p for p in root.iterdir() if p.is_dir() and re.fullmatch(r'\d{8}', p.name)):
        for row in plan_day(day):
            if row.get('new'):
                plan_folder(row, root)
            plan.append(row)
    errors = [r for r in plan if r.get('error')]
    flat = []
    for r in plan:
        flat.append(dict(date=r['folder'].parent.name, kind='folder', old=r['folder'].name, new=r.get('new') or '',
                         error=r.get('error', '')))
        for m in r.get('moves', []):
            flat.append(dict(date=r['folder'].parent.name, kind=m['kind'], old=f"{r['folder'].name}/{m['old']}",
                             new=f"{r.get('new')}/{m['new']}" if m['new'] else '(archive duplicate)', error=''))
        for n in r.get('notes', []):
            flat.append(dict(date=r['folder'].parent.name, kind='note', old=r['folder'].name, new='', error=n))
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    with (args.out / f'naming_plan_{stamp}.csv').open('w', encoding='utf-8-sig', newline='') as s:
        w = csv.DictWriter(s, fieldnames=('date', 'kind', 'old', 'new', 'error'))
        w.writeheader()
        w.writerows(flat)
    changes = sum(1 for f in flat if f['kind'] != 'note' and f['old'].rsplit('/', 1)[-1] != f['new'].rsplit('/', 1)[-1])
    print(f'{len(plan)} folders, {changes} renames planned, {len(errors)} blocked')
    for r in errors:
        print('BLOCKED', r['folder'], r['error'])
    if not args.apply:
        return
    if errors:
        raise SystemExit('Resolve blocked folders before --apply')
    alias_path = root / ALIAS_FILE
    aliases = read_json(alias_path) or {'format': 'xdf-name-map-v1', 'recordings': {}}
    log = []
    for r in plan:
        if not r.get('new'):
            continue
        source, target = r['folder'], r['folder'].with_name(r['new'])
        meta_path = source / 'session_info.json'
        meta = read_json(meta_path)
        previous_xdfs = {Path(x['path']).name: x for x in meta.get('recordings', [])} if meta else {}
        for m in r['moves']:
            old = source / m['old']
            if m['kind'] == 'duplicate':
                dest = args.archive / 'duplicates' / source.relative_to(root) / m['old']
                dest.parent.mkdir(parents=True, exist_ok=True)
                assert not dest.exists(), dest
                old.rename(dest)
                log.append(dict(action='archive_duplicate', old=str(old), new=str(dest)))
        recordings = []
        for m in r['moves']:
            if m['kind'] == 'duplicate':
                continue
            old, new = source / m['old'], source / m['new']
            if old != new:
                new.parent.mkdir(parents=True, exist_ok=True)
                assert not new.exists(), new
                old.rename(new)
                log.append(dict(action=m['kind'], old=str(old), new=str(new)))
            if m['kind'] == 'xdf':
                prior = previous_xdfs.get(Path(m['old']).name, {})
                rel = (target / m['new']).relative_to(root).as_posix()
                recordings.append(dict(path=rel, segment=prior.get('segment', m['segment']),
                                       original_xdf=prior.get('original_xdf', Path(m['old']).name),
                                       previous_path=(source / m['old']).relative_to(root).as_posix()))
                aliases['recordings'][rel] = dict(previous_path=(source / m['old']).relative_to(root).as_posix(),
                                                  previous_run=_run_label(source / m['old']),
                                                  previous_online=r['mode'] == 'online',
                                                  original_xdf=prior.get('original_xdf', Path(m['old']).name))
        if source != target:
            assert not target.exists(), target
            source.rename(target)
            log.append(dict(action='folder', old=str(source), new=str(target)))
        session = read_json(target / 'session.json')
        meta = meta or dict(format='keaiduo-session-v1', run_id=r['number'], task=r['task'], mode=r['mode'],
                            condition='脑控' if r['mode'] == 'online' else '摇杆手控 / 离线',
                            condition_tag='bci' if r['mode'] == 'online' else 'joystick',
                            session=session.get('session_id', source.name),
                            analysis_window_policy='through_task_end')
        meta.setdefault('previous_run_folders', [])
        if source.name != target.name and source.name not in meta['previous_run_folders']:
            meta['previous_run_folders'].append(source.name)
        meta['run_folder'] = target.name
        meta['session_path'] = target.relative_to(root).as_posix()
        if recordings or 'recordings' in meta:
            meta['recordings'] = recordings
        (target / 'session_info.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    alias_path.write_text(json.dumps(aliases, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.out / f'naming_applied_{stamp}.json').write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding='utf-8')
    print('APPLIED', len(log), 'operations')


if __name__ == '__main__':
    main()
