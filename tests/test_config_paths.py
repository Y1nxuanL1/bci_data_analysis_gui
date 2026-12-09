"""Machine-specific paths come only from PATHS in the top-level app.py."""
from pathlib import Path
import re
import subprocess
import sys

import pytest

from bci_data_analysis_gui import config as C

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = {'data_root_candidates', 'legacy_data_roots', 'output_parent', 'channel_layout_dir',
            'layout_xlsx', 'depth_csv', 'bga_shank_projection', 'local_dir', 'decoder_sdk_repo',
            'artifact_node', 'artifact_node_modules'}
# Drive-letter literals such as 'E:/AitBCI/...' in code outside app.py.
DRIVE_PATH = re.compile(r'''['"][A-Za-z]:[/\\]''')
# Searched install location of the bundled Node, used only when PATHS leaves it unset.
ALLOWED = {('bci_data_analysis_gui/control_comparison.py', "'C:/Program Files/WindowsApps'")}


def test_config_reads_every_path_from_app_py():
    assert C.APP_FILE == ROOT / 'app.py'
    assert REQUIRED <= set(C.PATHS)
    assert C.DATA_ROOT_CANDIDATES == tuple(Path(p) for p in C.PATHS['data_root_candidates'])
    assert C.DEFAULT_LAYOUT_XLSX.name == C.PATHS['layout_xlsx']
    assert C.DEFAULT_DEPTH_CSV.name == C.PATHS['depth_csv']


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
                if not any(relative == f and literal.startswith(a) for f, a in ALLOWED):
                    found.append(f'{relative}:{number}: {line.strip()}')
    assert not found, 'Set paths in app.py PATHS instead:\n' + '\n'.join(found)
