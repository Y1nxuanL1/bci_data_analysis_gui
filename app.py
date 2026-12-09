"""Start the BCI data-analysis GUI.

PATHS is the only place where machine-specific paths are set. GUI, CLI, worker
processes, tests and scripts all read it through bci_data_analysis_gui.config.
Keep this module free of side effects at import time: config loads it directly.
"""

PATHS = {
    # Data root: the first existing folder wins, so one list serves every computer.
    'data_root_candidates': [
        'D:/AitBCI/data/keaiduo',
        'E:/AitBCI/data/keaiduo',
    ],
    # Saved preferences under an old data root are mapped to the new one, if it exists.
    'legacy_data_roots': {
        'D:/AitBCI/keaiduo': 'D:/AitBCI/data/keaiduo',
        'D:/AitBCI/hanhuo': 'D:/AitBCI/data/hanhuo',
    },
    # None: replace the nearest `data` folder with `data_analysis_gui_output`
    # (E:/AitBCI/data/keaiduo -> E:/AitBCI/data_analysis_gui_output/keaiduo).
    # A path: results go to <output_parent>/<data root folder name>.
    'output_parent': None,
    # None: <data root>/channel_layout. File names below are relative to this folder.
    'channel_layout_dir': None,
    'layout_xlsx': 'TS3.0_ChannelMap_Final.xlsx',
    'depth_csv': '20260917_kad_channel_depth_TS-3.0_corrected.csv',
    'bga_shank_projection': 'BGA_shank_projection.png',
    # None: <repository>/.local (preferences, exports, SHA-256 cache).
    'local_dir': None,
    # bci-decoder-sdk git checkout used to regenerate and verify vendored snapshots.
    'decoder_sdk_repo': 'E:/AitBCI/bci-decoder-sdk',
    # Node for Excel export. None: search the bundled Codex runtime.
    'artifact_node': None,
    # node_modules for Excel export. None: <node folder>/../node_modules.
    'artifact_node_modules': None,
}


def main():
    from bci_data_analysis_gui.gui.app import main as run
    run()


if __name__ == '__main__':
    main()
