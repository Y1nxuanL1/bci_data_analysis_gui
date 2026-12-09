"""Export the experiment settings overview (试验设置一览) of recording days as PNG + CSV.

    uv run --locked python scripts/export_day_settings.py 20261208
    uv run --locked python scripts/export_day_settings.py 20261201 20261208 --data D:/AitBCI/data/hanhuo

Defaults come from PATHS in app.py: --data is the default data root and --out is
<result folder>/day_settings (e.g. E:/AitBCI/data_analysis_gui_output/keaiduo/day_settings).
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bci_data_analysis_gui import config as C  # noqa: E402
from bci_data_analysis_gui.day_settings import COLUMNS, export_day_settings  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('days', nargs='+', help='YYYYMMDD day folder names, or day folder paths')
    parser.add_argument('--data', type=Path, default=C.DEFAULT_DATA_ROOT, help='data root (default: app.py PATHS)')
    parser.add_argument('--out', type=Path, help='output folder (default: <result folder>/day_settings)')
    args = parser.parse_args(argv)
    out = args.out or C.default_output_root(args.data) / 'day_settings'
    for day in args.days:
        folder = Path(day) if Path(day).is_dir() else args.data / day
        if not folder.is_dir():
            parser.error(f'day folder not found: {folder}')
        rows, files = export_day_settings(folder, out, data_root=args.data)
        for row in rows:
            print(' | '.join(row[c] for c in COLUMNS))
        for path in files:
            print('wrote', path)


if __name__ == '__main__':
    main()
