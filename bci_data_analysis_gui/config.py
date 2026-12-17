"""Paths, fixed acquisition constants and user preference storage."""
from __future__ import annotations

from datetime import date
import importlib.util
import json
from pathlib import Path

TOOL_ROOT = Path(__file__).resolve().parents[1]
APP_FILE = TOOL_ROOT / 'app.py'


def _load_paths(app_file=APP_FILE) -> dict:
    """PATHS from the top-level app.py: the only place for machine-specific paths."""
    spec = importlib.util.spec_from_file_location('_bci_data_analysis_gui_app_paths', app_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.PATHS)


PATHS = _load_paths()


def _path(value, default: Path) -> Path:
    return Path(value).expanduser() if value else default


LOCAL_DIR = _path(PATHS.get('local_dir'), TOOL_ROOT / '.local')
PREFERENCES_PATH = LOCAL_DIR / 'preferences.json'
EXPORT_DIR = LOCAL_DIR / 'exports'
DATA_ROOT_CANDIDATES = tuple(Path(p) for p in PATHS['data_root_candidates'])
LEGACY_DATA_ROOTS = {Path(old): Path(new) for old, new in PATHS.get('legacy_data_roots', {}).items()}


def resolve_local_data_path(value) -> Path:
    path = Path(value)
    for previous, current in LEGACY_DATA_ROOTS.items():
        if path.is_absolute() and path.is_relative_to(previous) and current.is_dir():
            return current / path.relative_to(previous)
    return path


# Never required to exist: the first candidate is shown when none is present.
DEFAULT_DATA_ROOT = resolve_local_data_path(
    next((p for p in DATA_ROOT_CANDIDATES if p.is_dir()), DATA_ROOT_CANDIDATES[0]))
CHANNEL_LAYOUT_DIR = _path(PATHS.get('channel_layout_dir'), TOOL_ROOT / 'channel_layout')
DEFAULT_LAYOUT_XLSX = CHANNEL_LAYOUT_DIR / PATHS['layout_xlsx']


def report_layout_path(data_root, selected=''):
    """Respect explicit layouts. Resolve a missing built-in default on another computer."""
    path = Path(selected or DEFAULT_LAYOUT_XLSX).expanduser()
    if path.is_file() or path != DEFAULT_LAYOUT_XLSX:
        return path
    for directory in (Path(data_root or '.') / 'channel_layout', LOCAL_DIR / 'channel_layout'):
        candidate = directory / path.name
        if candidate.is_file():
            return candidate
    return path


DEPTH_CSVS = {subject: CHANNEL_LAYOUT_DIR / name for subject, name in PATHS['depth_csv'].items()}


IMPLANT_DATES = {
    'hanhuo': date(2026, 9, 9),
    'keaiduo': date(2026, 9, 16),
    'pingtou': date(2026, 11, 13),
}
_SUBJECTS = {name: name for name in IMPLANT_DATES.keys() | DEPTH_CSVS.keys()}
_SUBJECTS.update({'憨货': 'hanhuo', '可爱多': 'keaiduo', '平头': 'pingtou'})


def subject_id(paths):
    """Resolve one subject for a recording or a homogeneous report selection."""
    from .core.catalog import run_folder

    subjects = set()
    for path in map(Path, paths):
        folder = run_folder(path) or (path.parent.parent if path.parent.name.lower() == 'xdf' else path.parent)
        try:
            meta = json.loads((folder / 'session.json').read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            meta = {}
        subject = str(meta.get('subject_id') or '').strip().lower().removeprefix('sub-') if isinstance(meta, dict) else ''
        subject = _SUBJECTS.get(subject)
        names = (p.name.lower().removeprefix('sub-') for p in path.parents)
        directory = next((_SUBJECTS[n] for n in names if n in _SUBJECTS), '')
        if subject and directory and directory != subject:
            raise ValueError(f'被试目录与 session.json 不一致：{path}')
        subjects.add(subject or directory)
    if len(subjects) > 1:
        raise ValueError('不能混合多个被试，请按被试分别生成报告')
    return next(iter(subjects), '')


def subject_depth_csv(paths):
    return str(DEPTH_CSVS.get(subject_id(paths), ''))



BGA_SHANK_PROJECTION = CHANNEL_LAYOUT_DIR / PATHS['bga_shank_projection']
# Earlier built-in defaults, recognised by name so saved preferences upgrade to the current files.
BASE_LAYOUT_XLSX = CHANNEL_LAYOUT_DIR / '天枢3.0_ChannelMap.xlsx'
_DATED_LAYOUTS = sorted(CHANNEL_LAYOUT_DIR.glob('天枢3.0_ChannelMap[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9].xlsx'))
LEGACY_DEPTH_CSV = CHANNEL_LAYOUT_DIR / '20260917_kad_channel_depth_TS-3.0.csv'
LEGACY_LAYOUT_XLSX = CHANNEL_LAYOUT_DIR / 'TS-3.0 ChannelMap-4code.xlsx'
DECODER_SDK_REPO = _path(PATHS.get('decoder_sdk_repo'), TOOL_ROOT.parent / 'bci-decoder-sdk')
OUTPUT_PARENT = PATHS.get('output_parent')
OUTPUT_DIR_NAME = 'data_analysis_gui_output'


def default_output_root(data_root) -> Path:
    """Result folder parallel to the data folder.

    The nearest ancestor named `data` is replaced by a sibling `data_analysis_gui_output`, keeping the
    rest of the path: E:/AitBCI/data/keaiduo -> E:/AitBCI/data_analysis_gui_output/keaiduo. Without a
    `data` folder in the path the result folder sits next to the data folder:
    D:/rec/keaiduo -> D:/rec/data_analysis_gui_output/keaiduo. PATHS['output_parent'] in app.py
    overrides this with <output_parent>/<data root folder name>.
    """
    path = Path(data_root).expanduser()
    if not path.is_absolute():
        path = path.resolve()
    if OUTPUT_PARENT:
        return Path(OUTPUT_PARENT).expanduser() / path.name
    parts = path.parts
    for i in range(len(parts) - 1, 0, -1):
        if parts[i].lower() == 'data':
            return Path(*parts[:i], OUTPUT_DIR_NAME, *parts[i + 1:])
    if path.parent == path:                         # drive / filesystem root
        return path / OUTPUT_DIR_NAME
    return path.parent / OUTPUT_DIR_NAME / path.name

# Acquisition facts shared by all recordings handled here.
N_COLUMNS = 512            # transmitted channels per frame
N_ELECTRODES = 1024        # sites on the array
FRAME_SECONDS = 0.020      # configured integration window per frame
MAX_CODE = 3               # 2-bit counts: 3 means ">= 3"
DIRECTION_LABELS = ('0°', '45°', '90°', '135°', '180°', '225°', '270°', '315°')
DIRECTION_ANGLES = tuple(range(0, 360, 45))

REQUIRED_STREAMS = ('spike_counts', 'spike_counts_metadata', 'cursortasks_events', 'cursortasks_cursor_state')
DECODER_STREAM = 'cursortasks_decoder_velocity'

# Cursor-state columns (see XDF channel labels).
C_X, C_Y, C_VX, C_VY, C_TX, C_TY, C_BLOCK, C_ORDER, C_TRIAL, C_ACTIVE = 2, 3, 4, 5, 6, 7, 8, 9, 10, 11


def load_preferences() -> dict:
    try:
        values = json.loads(PREFERENCES_PATH.read_text(encoding='utf-8'))
        for key in ('data_root', 'layout_path'):
            if values.get(key):
                values[key] = str(resolve_local_data_path(values[key]))
        # Upgrade the previous built-in default; retain explicit custom layouts.
        saved = values.get('layout_path', '')
        if not saved or Path(saved).name.startswith('天枢3.0_ChannelMap') or Path(saved).name in (LEGACY_LAYOUT_XLSX.name, DEFAULT_LAYOUT_XLSX.name):
            values['use_layout'] = True
            values['layout_path'] = str(DEFAULT_LAYOUT_XLSX)
        def upgrade_depth(node):
            if not isinstance(node, dict):
                return
            if node.get('depth_csv') and Path(node['depth_csv']).name in (LEGACY_DEPTH_CSV.name, *PATHS['depth_csv'].values()):
                node['depth_csv'] = ''
            elif node.get('depth_csv'):
                node['depth_csv'] = str(resolve_local_data_path(node['depth_csv']))
            for child in node.values():
                upgrade_depth(child)
        upgrade_depth(values)
        return values
    except (OSError, ValueError):
        return {}


def save_preferences(values: dict) -> None:
    try:
        LOCAL_DIR.mkdir(parents=True, exist_ok=True)
        PREFERENCES_PATH.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding='utf-8')
    except OSError:
        pass
