"""Machine-specific paths come only from PATHS in the top-level app.py."""
from pathlib import Path
import re
import subprocess
import sys

import pytest

from bci_data_analysis_gui import config as C

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {'data_root_candidates', 'legacy_data_roots', 'output_parent', 'channel_layout_dir',
            'layout_xlsx', 'depth_csv', 'bga_shank_projection', 'local_dir', 'decoder_sdk_repo'}
# Drive-letter literals such as 'E:/AitBCI/...' in code outside app.py.
DRIVE_PATH = re.compile(r'''['"][A-Za-z]:[/\\]''')


def test_config_reads_every_path_from_app_py():
    assert C.APP_FILE == ROOT / 'app.py'
    assert REQUIRED <= set(C.PATHS)
    assert C.DATA_ROOT_CANDIDATES == tuple(Path(p) for p in C.PATHS['data_root_candidates'])
    assert C.DEFAULT_LAYOUT_XLSX.name == C.PATHS['layout_xlsx']
    assert {k: v.name for k, v in C.DEPTH_CSVS.items()} == C.PATHS['depth_csv']


def test_loading_paths_does_not_start_or_import_the_gui():
    code = ('import sys; from bci_data_analysis_gui import config; '
            "assert 'tkinter' not in sys.modules and 'bci_data_analysis_gui.gui.app' not in sys.modules; "
            "print(len(config.PATHS))")
    done = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_load_paths_uses_the_given_app_file(tmp_path):
    app = tmp_path / 'app.py'
    app.write_text("PATHS = {'data_root_candidates': ['X:/elsewhere']}\n", encoding='utf-8')
    assert C._load_paths(app) == {'data_root_candidates': ['X:/elsewhere']}


def test_output_parent_overrides_the_derived_output_root(monkeypatch, tmp_path):
    data = tmp_path / 'data' / 'keaiduo'
    assert C.default_output_root(data) == tmp_path / C.OUTPUT_DIR_NAME / 'keaiduo'
    monkeypatch.setattr(C, 'OUTPUT_PARENT', str(tmp_path / 'results'))
    assert C.default_output_root(data) == tmp_path / 'results' / 'keaiduo'


def test_report_layout_honors_selection_and_finds_subject_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(C, 'DEFAULT_LAYOUT_XLSX', tmp_path / 'missing' / 'map.xlsx')
    data = tmp_path / 'hanhuo'
    layout = data / 'channel_layout' / 'map.xlsx'
    layout.parent.mkdir(parents=True)
    layout.touch()
    assert C.report_layout_path(data, str(C.DEFAULT_LAYOUT_XLSX)) == layout
    custom = tmp_path / 'custom.xlsx'
    assert C.report_layout_path(data, str(custom)) == custom
    custom.touch()
    assert C.report_layout_path(data, str(custom)) == custom


def test_legacy_data_roots_map_only_when_the_new_root_exists(monkeypatch, tmp_path):
    old, new = tmp_path / 'keaiduo', tmp_path / 'data' / 'keaiduo'
    monkeypatch.setattr(C, 'LEGACY_DATA_ROOTS', {old: new})
    assert C.resolve_local_data_path(old / '20261111') == old / '20261111'
    new.mkdir(parents=True)
    assert C.resolve_local_data_path(old / '20261111') == new / '20261111'


@pytest.mark.parametrize('folder', ['bci_data_analysis_gui', 'scripts'])
def test_no_hardcoded_drive_paths_outside_app_py(folder):
    # Tracked files only: local, uncommitted one-off scripts are not part of the repository.
    listed = subprocess.run(['git', 'ls-files', '--', f'{folder}/*.py'], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode:
        pytest.skip('not a git checkout')
    found = []
    for relative in sorted(listed.stdout.split()):
        path = ROOT / relative
        if '/decoders/vendor/sdk_' in relative:
            continue  # byte-identical third-party snapshots
        for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            for match in DRIVE_PATH.finditer(line):
                literal = line[match.start():].split(',')[0].split(')')[0]
                found.append(f'{relative}:{number}: {literal}')
    assert not found, 'Set paths in app.py PATHS instead:\n' + '\n'.join(found)


def test_subject_selection_and_old_preferences(tmp_path, monkeypatch):
    import json

    kad = tmp_path / 'keaiduo' / 'a.xdf'
    hh = tmp_path / 'renamed' / 'xdf' / 'b.xdf'
    hh.parent.mkdir(parents=True)
    (hh.parent.parent / 'session.json').write_text('{"subject_id":"sub-hanhuo"}')
    assert C.subject_depth_csv([kad]) == str(C.DEPTH_CSVS['keaiduo'])
    assert C.subject_depth_csv([hh]) == str(C.DEPTH_CSVS['hanhuo'])
    assert C.subject_depth_csv([tmp_path / 'unknown.xdf']) == ''
    with pytest.raises(ValueError, match='混合'):
        C.subject_depth_csv([kad, hh])
    prefs = tmp_path / 'preferences.json'
    prefs.write_text(json.dumps(dict(layout_path=str(tmp_path / C.DEFAULT_LAYOUT_XLSX.name),
                                     s14=dict(depth_csv=str(tmp_path / C.DEPTH_CSVS['keaiduo'].name)))))
    monkeypatch.setattr(C, 'PREFERENCES_PATH', prefs)
    migrated = C.load_preferences()
    assert migrated['layout_path'] == str(C.DEFAULT_LAYOUT_XLSX)
    assert migrated['s14']['depth_csv'] == ''


def test_bundled_references_match_documented_hashes():
    import hashlib

    readme = (ROOT / 'README.md').read_text(encoding='utf8')
    for path in [C.DEFAULT_LAYOUT_XLSX, *C.DEPTH_CSVS.values()]:
        assert path.parent == ROOT / 'channel_layout'
        assert hashlib.sha256(path.read_bytes()).hexdigest() in readme
