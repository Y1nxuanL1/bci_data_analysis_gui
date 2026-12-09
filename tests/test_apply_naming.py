"""scripts/apply_keaiduo_naming.py: dry run never touches the archive; --apply renames."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'apply_keaiduo_naming.py'


@pytest.fixture
def naming():
    spec = importlib.util.spec_from_file_location('apply_keaiduo_naming', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def archive(root):
    day = root / '20261201'
    numbered = day / 'run-001-Grid-offline'
    numbered.mkdir(parents=True)
    # An unnumbered CursorTasks session folder takes the next free run number.
    session = day / 'gridtask_sub-keaiduo_20261201-103000'
    session.mkdir()
    (session / 'session.json').write_text(json.dumps(
        {'task_mode': 'grid', 'started_at': '2026-12-01T10:30:00'}), encoding='utf-8')
    (session / 'task_config.json').write_text(json.dumps(
        {'GRID_TASK': {'GRID_ROWS': 7, 'GRID_COLS': 7}, 'CONTROL': {'BCI_ENABLED': True}}), encoding='utf-8')
    return numbered, session


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() if p.is_file() else None for p in sorted(root.rglob('*'))}


def run(naming, monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', ['apply_keaiduo_naming.py', *map(str, args)])
    naming.main()


def test_dry_run_only_writes_the_plan(naming, monkeypatch, tmp_path, capsys):
    data = tmp_path / 'data'
    archive(data)
    before = snapshot(data)
    run(naming, monkeypatch, '--data', data, '--out', tmp_path / 'plan', '--archive', tmp_path / 'dups')
    assert snapshot(data) == before
    assert not (tmp_path / 'dups').exists()
    plan, = (tmp_path / 'plan').glob('naming_plan_*.csv')
    text = plan.read_text(encoding='utf-8-sig')
    assert 'gridtask_sub-keaiduo_20261201-103000' in text and 'run-002-Grid-online' in text
    assert '0 blocked' in capsys.readouterr().out


def test_apply_renames_unnumbered_session_and_records_previous_name(naming, monkeypatch, tmp_path):
    data = tmp_path / 'data'
    numbered, session = archive(data)
    run(naming, monkeypatch, '--data', data, '--out', tmp_path / 'plan', '--archive', tmp_path / 'dups', '--apply')
    renamed, = [p for p in (data / '20261201').iterdir() if p.name.startswith('run-002-Grid-online')]
    assert not session.exists() and numbered.is_dir()
    info = json.loads((renamed / 'session_info.json').read_text(encoding='utf-8'))
    assert info['run_folder'] == renamed.name and session.name in info['previous_run_folders']
    # Re-running finds nothing left to rename.
    before = snapshot(data)
    run(naming, monkeypatch, '--data', data, '--out', tmp_path / 'plan2', '--archive', tmp_path / 'dups', '--apply')
    assert {k for k in snapshot(data) if not k.endswith('.xdf_name_map.json')} == \
           {k for k in before if not k.endswith('.xdf_name_map.json')}
