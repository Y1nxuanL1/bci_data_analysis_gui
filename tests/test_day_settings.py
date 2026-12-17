"""Daily experiment settings overview (试验设置一览) and its command-line export."""
import csv
from datetime import datetime, timedelta
import json
import math

from bci_data_analysis_gui.day_settings import COLUMNS, TRIAL_THRESHOLD, day_rows, export_day_settings

DAY = '20261201'


def make_run(day, name, *, bci, started, trials, status='complete', blocks=1, xdf=False):
    folder = day / name
    folder.mkdir(parents=True)
    config = {'TASK_INFO': {'TASK_MODE': 'grid'},
              'GRID_TASK': {'GRID_ROWS': 7, 'GRID_COLS': 7, 'NUM_BLOCKS': blocks, 'PREVIEW_NEXT_TARGET': True},
              'CONTROL': {'BCI_ENABLED': bci, 'JOYSTICK_ENABLED': not bci, 'POS_SCALE_FACTOR': .042,
                          'BCI_VELOCITY_SCALE': 2.0},
              'GENERAL_TIMING': {'DWELL_TIME_SEC': .01},
              'REALTIME_DECODER': {'ENABLED': bci, 'ACTIVE_MODEL': 'kf', 'ONLINE_UPDATE': {'ENABLED': False}}}
    (folder / 'task_config.json').write_text(json.dumps(config), encoding='utf-8')
    start = datetime.strptime(DAY + started, '%Y%m%d%H:%M:%S')
    (folder / 'session.json').write_text(json.dumps(dict(
        task_mode='grid', status=status, started_at=start.isoformat(),
        ended_at=(start + timedelta(seconds=2 * trials)).isoformat())), encoding='utf-8')
    fields = ['task_mode', 'session_timestamp_iso', 'trial_num_overall', 'block_num', 'outcome',
              'trial_start_iso', 'acquisition_iso', 'trial_duration_sec']
    with (folder / 'trials.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in range(trials):
            t = start + timedelta(seconds=2 * i)
            writer.writerow(dict(task_mode='grid', session_timestamp_iso=start.isoformat(), trial_num_overall=i + 1,
                                 block_num=1, outcome='acquired', trial_start_iso=t.isoformat(),
                                 acquisition_iso=(t + timedelta(seconds=2)).isoformat(), trial_duration_sec=2))
    if xdf:
        (folder / 'xdf').mkdir()
        (folder / 'xdf' / 'rec-001-spike.xdf').write_bytes(b'XDF:')
    return folder


def test_initial_decoder_prefers_session_and_falls_back_to_active_model(tmp_path):
    day = tmp_path / DAY
    legacy = {'KF': 'models/legacy/weights.pkl', 'OTHER': 'models/other/weights.pkl'}
    cases = [
        ({'weights_path': r'C:\models\recorded\weights.pkl'}, legacy, 'recorded'),
        ({'weights_path': 'models/current/weights.pkl'}, None, 'current'),
        ({'weights_path': '  '}, legacy, 'legacy'),
        (None, legacy, 'legacy'),
        ({'weights_path': None}, None, '未记录'),
        ({}, {}, '未记录'),
    ]
    for i, (decoder, paths, _) in enumerate(cases, 1):
        folder = make_run(day, f'run-{i:03d}-Grid-online', bci=True, started=f'10:0{i}:00', trials=2)
        for name in ('session.json', 'task_config.json'):
            file = folder / name
            data = json.loads(file.read_text(encoding='utf-8'))
            if name == 'session.json':
                data['decoder'] = decoder
            else:
                data['REALTIME_DECODER']['ONLINE_UPDATE']['INITIAL_WEIGHT_PATHS'] = paths
            file.write_text(json.dumps(data), encoding='utf-8')
    assert [r['初始解码器'] for r in day_rows(day)] == [expected for _, _, expected in cases]


def test_day_rows_list_every_run_in_start_order_with_flags(tmp_path):
    day = tmp_path / DAY
    make_run(day, 'run-001-Grid-offline', bci=False, started='10:00:00', trials=60, xdf=True)
    make_run(day, 'run-002-Grid-online', bci=True, started='09:00:00', trials=10, status='interrupted', blocks=4)
    rows = day_rows(day)
    assert [r['实验编号'] for r in rows] == ['2', '1']  # chronological, not folder order
    online, joystick = rows
    assert (online['控制方式'], joystick['控制方式']) == ('脑控', '摇杆')
    assert online['任务'] == joystick['任务'] == 'Grid 7×7'
    assert online['_flag'] and not joystick['_flag']  # < TRIAL_THRESHOLD trials
    assert '中断（1/4 block）' in online['备注'] and f'<{TRIAL_THRESHOLD} trial' in online['备注']
    assert '无神经数据' in online['备注'] and '固定解码器' in online['备注']
    assert (online['XDF'], joystick['XDF']) == ('无', '有')
    assert joystick['Trial 成功/总数'] == '60/60' and joystick['成功率'] == '100%'
    assert math.isfinite(float(joystick['BPS median']))
    assert (joystick['光标速度'], online['脑控速度']) == ('×3.5', '×2')


def test_export_writes_png_and_csv_with_fixed_columns(tmp_path):
    day = tmp_path / DAY
    make_run(day, 'run-001-Grid-offline', bci=False, started='10:00:00', trials=60)
    rows, files = export_day_settings(day, tmp_path / 'out')
    png, table = files
    assert png.suffix == '.png' and png.stat().st_size > 0
    with table.open(encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == [*COLUMNS, '数据文件夹']
        assert [row['实验编号'] for row in reader] == ['1']
    assert list(COLUMNS[-3:]) == ['开始', '结束', '备注']


def test_command_line_resolves_day_names_against_the_data_root(tmp_path, capsys):
    import importlib.util
    from pathlib import Path

    make_run(tmp_path / DAY, 'run-001-Grid-offline', bci=False, started='10:00:00', trials=60)
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'export_day_settings.py'
    spec = importlib.util.spec_from_file_location('export_day_settings', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main([DAY, '--data', str(tmp_path), '--out', str(tmp_path / 'out')])
    assert (tmp_path / 'out' / f'X00_00_Day_Settings_{DAY}.csv').is_file()
    assert 'wrote' in capsys.readouterr().out


def test_one_click_report_exports_the_last_day(tmp_path):
    from bci_data_analysis_gui.report_layout import CATEGORIES
    from bci_data_analysis_gui.reporting import render_day_settings

    early = make_run(tmp_path / '20261130', 'run-001-Grid-offline', bci=False, started='10:00:00', trials=60)
    late = make_run(tmp_path / DAY, 'run-001-Grid-online', bci=True, started='10:00:00', trials=60)
    make_run(tmp_path / DAY, 'run-002-Grid-offline', bci=False, started='11:00:00', trials=10)
    work = tmp_path / 'report'
    result = render_day_settings(work, dict(recordings=[dict(path=str(early / 'xdf/rec-001-spike.xdf'))],
                                            online_behavior_folders=[str(late)]))
    assert result['date'] == DAY and result['rows'] == 2  # every run of that day, below-threshold included
    assert result['files'] == [f'{CATEGORIES[0]}/X00_00_Day_Settings_{DAY}.png',
                               f'{CATEGORIES[0]}/X00_00_Day_Settings_{DAY}.csv']
    assert all((work / path).is_file() for path in result['files'])


def test_daily_settings_repair_missing_csv(tmp_path):
    from bci_data_analysis_gui.report_drawings import Drawings, day_settings
    folder = make_run(tmp_path / DAY, 'run-001-Grid-online', bci=True, started='10:00:00', trials=60)
    pool = tmp_path / 'pool'
    for missing in (None, 'deleted', 'empty'):
        drawings = Drawings(pool, 100)
        day_settings(drawings, dict(recordings=[], online_behavior_folders=[str(folder)]), lambda *a, **kw: None)
        assert not drawings.manifest()['failures']
        png, = drawings.root.rglob('*.png')
        table = png.with_suffix('.csv')
        assert table.stat().st_size and len(drawings.drawn) == 1
        if missing is None:
            table.unlink()
        elif missing == 'deleted':
            table.write_bytes(b'')


def test_failed_behavior_export_keeps_settings_and_daily_csv(tmp_path, monkeypatch):
    from bci_data_analysis_gui import control_comparison, reporting
    from bci_data_analysis_gui.report_layout import CATEGORIES
    folder = make_run(tmp_path / DAY, 'run-001-Grid-online', bci=True, started='10:00:00', trials=60)
    def fail(*args):
        raise OSError('workbook unavailable')
    monkeypatch.setattr(control_comparison, 'render_comparison', fail)
    _, report = reporting.report_plan([], lambda s: s.defaults(), online_behavior_folders=[str(folder)],
                                      include_run_exports=True)
    report['root'] = str(tmp_path / 'report')
    failures = []
    result = reporting.assemble_report(report, [], failures, 100, lambda *a, **kw: None)
    assert len(failures) == 1 and failures[0]['message'] == 'workbook unavailable'
    assert (result / CATEGORIES[0] / f'X00_00_Day_Settings_{DAY}.csv').is_file()
    assert list((result.parent / 'individual_runs' / '绘图' / CATEGORIES[0]).glob('*.csv'))


def test_assist_only_flag_sets_bci_speed_to_zero(tmp_path):
    from bci_data_analysis_gui.core.run_config import config_tags, naming_config

    folder = make_run(tmp_path / DAY, 'run-008-Grid-online', bci=True, started='10:00:00', trials=60)
    config = json.loads((folder / 'task_config.json').read_text(encoding='utf-8'))
    # As saved on 2026-12-10: assist only, decoder off, BCI_VELOCITY_SCALE still recorded as 1.0.
    config['CONTROL'].update(BCI_ASSIST_ONLY=True, BCI_VELOCITY_SCALE=1.0,
                             BCI_TARGET_ASSIST_ENABLED=True, BCI_TARGET_ASSIST_SPEED=400.0)
    (folder / 'task_config.json').write_text(json.dumps(config), encoding='utf-8')
    fields = naming_config(config)
    assert fields['bci_velocity_scale'] == 0 and fields['bci_assist_only'] is True
    assert not any(tag.startswith('bc') for tag in config_tags(config, 'grid', True))
    row, = day_rows(tmp_path / DAY)
    assert (row['控制方式'], row['脑控速度'], row['辅助速度']) == ('纯辅助', '×0', '400')
    config['CONTROL']['BCI_ASSIST_ONLY'] = False
    assert naming_config(config)['bci_velocity_scale'] == 1.0


def test_run_axis_table_labels_zero_bci_speed_as_pure_assist(tmp_path):
    from bci_data_analysis_gui.core.run_axis import run_columns

    folders = {}
    for name, flags in (('run-007-Grid-online', {}), ('run-008-Grid-online', {'BCI_ASSIST_ONLY': True})):
        folder = make_run(tmp_path / DAY, name, bci=True, started='10:00:00', trials=60)
        config = json.loads((folder / 'task_config.json').read_text(encoding='utf-8'))
        config['CONTROL'].update(flags)
        (folder / 'task_config.json').write_text(json.dumps(config), encoding='utf-8')
        folders[name] = folder
    rows = [dict(date='2026-12-01', run=name[4:7], run_key=str(folder), task='Grid', online=True)
            for name, folder in folders.items()]
    fields, cells = run_columns(rows)
    control, speed = fields.index('控制方式') - 1, fields.index('脑控速度') - 1  # cells omit 日期
    assert [(c[control], c[speed]) for c in cells] == [('脑控', '×2'), ('纯辅助', '×0')]


def test_assist_display_scope_and_mixed_report(tmp_path):
    from bci_data_analysis_gui.core.run_axis import report_run_axes, run_columns

    rows = []
    for subject, day in [('hanhuo', '20261216'), ('keaiduo', '20261207'), ('keaiduo', '20261208')]:
        folder = make_run(tmp_path / subject / day, 'run-001-Grid-online', bci=True, started='10:00:00', trials=1)
        path = folder / 'task_config.json'
        cfg = json.loads(path.read_text())
        cfg['CONTROL'].update(BCI_TARGET_ASSIST_ENABLED=True, BCI_TARGET_ASSIST_SPEED=200,
                              BCI_TARGET_ASSIST_TRIALS=200, BCI_TARGET_ASSIST_DECAY_MODE='block',
                              BCI_TARGET_ASSIST_DECAY_PER_REFIT=.02)
        path.write_text(json.dumps(cfg))
        (folder / 'bci_target_assist_state.json').write_text('{"active":false,"assist_speed":200}')
        rows.append(dict(run_key=str(folder), date=day, online=True, run='1'))
    assert '辅助速度' in run_columns(rows)[0]
    with report_run_axes([]):
        assert '辅助速度' in run_columns(rows[:2])[0]
        fields, cells = run_columns(rows[1:])
        assert fields[-4:] == ['辅助模式', '初始辅助速度', '辅助截止', '最终辅助速度']
        assert cells[0][-4:] == ['—', '200', '—', '—']
        assert cells[1][-4:] == ['限次', '200', '200T', '0']
    _, files = export_day_settings(folder.parent, tmp_path / 'standalone')
    with files[1].open(encoding='utf-8-sig') as handle:
        assert '辅助速度' in next(csv.reader(handle))


def test_report_assist_decay_and_last_recorded_speed(tmp_path):
    from bci_data_analysis_gui.core.run_axis import report_run_axes, run_columns

    day = tmp_path / 'keaiduo' / '20261216'
    folder = make_run(day, 'run-003-CO8-online', bci=True, started='10:00:00', trials=1)
    path = folder / 'task_config.json'
    cfg = json.loads(path.read_text())
    cfg['CONTROL'].update(BCI_TARGET_ASSIST_ENABLED=True, BCI_TARGET_ASSIST_SPEED=90,
                          BCI_TARGET_ASSIST_DECAY_EVERY_BLOCKS=8, BCI_TARGET_ASSIST_DECAY_PER_BLOCK=.1,
                          BCI_TARGET_ASSIST_UNTIL_BLOCK=80)
    path.write_text(json.dumps(cfg))
    row = dict(run_key=str(folder), date='2026-12-16', online=True, run='3')
    with report_run_axes([]):
        assert run_columns([row])[1][0][-1] == '未记录'
        (folder / 'bci_target_assist_history.jsonl').write_text(
            '{"active":true,"assist_speed":90}\n{"active":true,"assist_speed":17.999999999999996}\n{')
        fields, cells = run_columns([row])
        assert cells[0][-6:] == ['递减', '90', '8B', '10%', '80B', '18']
    _, files = export_day_settings(day, tmp_path / 'report', report=True)
    with files[1].open(encoding='utf-8-sig') as handle:
        saved = next(csv.DictReader(handle))
    assert '辅助速度' not in saved
    assert [saved[key] for key in fields[-6:]] == cells[0][-6:]
