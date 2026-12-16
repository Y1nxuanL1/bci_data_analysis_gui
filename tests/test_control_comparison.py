import csv,json
from pathlib import Path
from datetime import datetime,timedelta
import pytest
from bci_data_analysis_gui.control_comparison import discover,collect,source_signature
from bci_data_analysis_gui.report_run_pool import RunPool
from bci_data_analysis_gui.report_layout import BEHAVIOR, SUPPLEMENTARY

def make_run(root,day,number,bci=False,seconds=10):
    folder=root/day/f'run-{number:03d}-Grid-test';folder.mkdir(parents=True)
    cfg={'GRID_TASK':{'GRID_ROWS':8,'GRID_COLS':8,'PREVIEW_NEXT_TARGET':True},'CONTROL':{'BCI_ENABLED':bci,'JOYSTICK_ENABLED':True},'GENERAL_TIMING':{'DWELL_TIME_SEC':.2}}
    (folder/'task_config.json').write_text(json.dumps(cfg))
    start=datetime.strptime(day,'%Y%m%d')
    fields=['task_mode','session_timestamp_iso','trial_num_overall','block_num','outcome','trial_start_iso','acquisition_iso','trial_duration_sec']
    with (folder/'trials.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i in range(7):
            t=start+timedelta(seconds=i*seconds)
            w.writerow(dict(task_mode='grid',session_timestamp_iso=str(start),trial_num_overall=i+1,block_num=1,outcome='acquired',trial_start_iso=t.isoformat(),acquisition_iso=(t+timedelta(seconds=seconds)).isoformat(),trial_duration_sec=seconds))
    return folder

def test_discover_csv_only_days_and_exclude_1116(tmp_path):
    a=make_run(tmp_path,'20261110',1);b=make_run(tmp_path,'20261117',1)
    make_run(tmp_path,'20261116',1);c=make_run(tmp_path,'20261123',1)
    assert discover([a/'xdf/test.xdf',c/'xdf/test.xdf'])==[a,b,c]


def test_portable_workbook_preserves_four_sheets_and_literal_config(tmp_path, monkeypatch):
    import zipfile
    from xml.etree import ElementTree as ET
    from bci_data_analysis_gui.control_comparison import export_workbook

    monkeypatch.setenv('PATH', '')
    path = tmp_path / '统计.xlsx'
    payload = dict(rows=[dict(date='2026-12-14', control='BCI', success_rate=.75, run=1)],
                   changes=[], method='60 s',
                   full_config=[dict(config_key='run001', source='task_config.json',
                                     fields={'CONTROL.TEST': '=1+1', 'MODEL': None})])
    export_workbook(payload, path)
    with zipfile.ZipFile(path) as book:
        assert book.testzip() is None
        sheets = ET.fromstring(book.read('xl/workbook.xml')).findall('.//{*}sheet')
        assert [s.get('name') for s in sheets] == ['逐run统计', '历次配置变化', '完整配置对比', '方法与来源']
        strings = book.read('xl/sharedStrings.xml').decode()
        assert '=1+1' in strings and 'null（保存值）' in strings
        assert not ET.fromstring(book.read('xl/worksheets/sheet3.xml')).findall('.//{*}f')
        assert b'<v>0.75</v>' in book.read('xl/worksheets/sheet1.xml')

def test_failed_excel_keeps_csv_and_links_daily_plots(tmp_path, monkeypatch):
    from bci_data_analysis_gui import control_comparison as cc

    def fail(*args):
        raise PermissionError('locked workbook')

    plot = tmp_path / BEHAVIOR / '2026-12-14_BCI_Joystick_BPS_TTT.png'
    monkeypatch.setattr(cc, 'export_workbook', fail)
    monkeypatch.setattr(cc, 'export_summary_figures', lambda *a, **kw: [])
    monkeypatch.setattr(cc, 'export_day_figures', lambda *a, **kw: [plot])
    monkeypatch.setattr(cc, 'export_report_variants', lambda *a, **kw: {})
    result = cc.export_comparison(dict(rows=[dict(status='ok')], samples={}), tmp_path, 100)
    assert result['excel_error'] == 'locked workbook' and 'excel' not in result
    assert result['by_day_pngs'] == [str(plot.relative_to(tmp_path))]
    assert (plot.parent / 'run_statistics.csv').is_file()
    index = (plot.parent / 'index.html').read_text(encoding='utf-8')
    assert 'run_statistics.csv' in index and cc.WORKBOOK_NAME not in index


def test_filtered_report_keeps_explicit_csv_only_run(tmp_path, monkeypatch):
    from bci_data_analysis_gui import control_comparison

    recorded = make_run(tmp_path, '20261123', 1).rename(tmp_path / '20261123/run-001-Grid-offline')
    csv_only = make_run(tmp_path, '20261123', 2, bci=True).rename(tmp_path / '20261123/run-002-Grid-online')
    make_run(tmp_path, '20261123', 3).rename(tmp_path / '20261123/run-003-Grid-offline')
    report = dict(recordings=[dict(path=str(recorded / 'xdf/test.xdf'))],
                  online_behavior_folders=[str(csv_only)], run_filter={})
    monkeypatch.setattr(control_comparison, 'export_comparison', lambda payload, *args: payload)
    result = control_comparison.render_comparison(
        tmp_path, report, 100, lambda *args, **kwargs: None, RunPool(tmp_path / 'pool'))
    assert [row['run'] for row in result['rows']] == ['001', '002']


def test_control_join_short_run_and_source_invalidation(tmp_path):
    a=make_run(tmp_path,'20261123',1,False,5);b=make_run(tmp_path,'20261123',2,True,10)
    pool=RunPool(tmp_path/'pool');data=collect([a,b],pool)
    x,y=data['rows'];assert x['control']=='Joystick' and y['control']=='BCI'
    assert x['windows']==1 and y['windows']==11
    assert x['bps_median']==pytest.approx(1.2) and y['bps_median']==pytest.approx(.6)
    assert x['rt_median_s']==5 and y['rt_median_s']==10
    assert x['preview_next_target'] is True
    assert len({r['config_key'] for r in data['rows']})==2
    old=source_signature([a,b]);cfg=json.loads((a/'task_config.json').read_text());cfg['GRID_TASK']['PREVIEW_NEXT_TARGET']=False
    (a/'task_config.json').write_text(json.dumps(cfg))
    assert old!=source_signature([a,b])
    data=collect([a,b],pool,include_samples=True);assert data['rows'][0]['preview_next_target'] is False
    samples = data['samples'][data['rows'][0]['config_key']]
    assert samples['bps'] == pytest.approx([1.2])
    assert samples['ttt'] == [5] * 7

def test_binary_workbook_attachment_survives_export(tmp_path):
    from bci_data_analysis_gui import storage
    from bci_data_analysis_gui.sections.base import SectionResult
    from bci_data_analysis_gui.sections.x10_control_comparison_v1.section import SECTION
    result=SectionResult(attachments={'stats.xlsx':b'PK\x03\x04\x00binary\xff','note.txt':'中文'})
    out=tmp_path/'result'
    saved=storage.save_result(result,out,'test',dict(recordings=[],criteria={},params={},code='test'),SECTION,[])
    assert (out/saved['attachments']['stats.xlsx']).read_bytes()==b'PK\x03\x04\x00binary\xff'
    assert (out/saved['attachments']['note.txt']).read_text(encoding='utf-8')=='中文'


def test_long_run_name_leaves_room_for_chinese_footer():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from bci_data_analysis_gui.control_comparison import figure
    from bci_data_analysis_gui.core.style import finish_figure

    name = 'run-005-Grid-online-7x7-sp042-bc125-dw001-nextT-nearby3-ass150'
    row = dict(date='2026-11-26', run='005', run_name=name, plot_id='63', control='BCI')
    fig = figure([row], 'grid', '脑控与离线摇杆')
    finish_figure(fig)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    axis_label = fig.axes[-1].xaxis.label.get_window_extent(renderer)
    footnote = fig.texts[-1].get_window_extent(renderer)
    assert footnote.y1 < axis_label.y0


def test_report_labels_all_median_and_peak_points_for_dense_axes():
    from matplotlib.text import Annotation
    from bci_data_analysis_gui.control_comparison import figure
    from bci_data_analysis_gui.core.run_axis import report_run_axes

    row = dict(date='2026-12-01', run='004', run_folder='', plot_id='48', control='BCI', mode='grid',
               bps_median=5.43, bps_q1=5.05, bps_q3=6.18, bps_peak=6.74,
               rt_median_s=.813, rt_q1_s=.569, rt_q3_s=1.29)
    rows = [dict(row, run=str(i), plot_id=str(i)) for i in range(17)]
    with report_run_axes([]):
        fig = figure(rows, None, 'Report', label_all_points=True)
    table = fig.axes[-1].child_axes[0]
    assert table.get_yticklabels()[-1].get_text() == '辅助速度'
    for ax, expected in zip(fig.axes, [{'5.43', '6.74'}, {'0.813'}]):
        annotations = [a for a in ax.texts if isinstance(a, Annotation)]
        assert len(annotations) == len(rows) * len(expected)
        assert {a.get_text() for a in annotations} == expected


def test_report_lag_is_last_table_row_and_preserves_zero():
    from bci_data_analysis_gui.core.run_axis import report_run_axes, run_columns
    from bci_data_analysis_gui.sections.s13_online_behavior_v1.rolling_bps import grid_run_figure

    rows = [dict(date='2026-12-02', run=str(i), run_key=str(i), online=True, task='Grid',
                 bps_median=3, bps_q1=2, bps_q3=4, bps_peak=5) for i in (1, 2)]
    offline = dict(rows[0], run='3', run_key='3', online=False)
    with report_run_axes([], {'1': 6, '2': 0}):
        fields, cells = run_columns([*rows, offline])
        _, fig = grid_run_figure(rows)
    assert fields[-1] == '解码延迟'
    assert [row[-1] for row in cells] == [6, 0, '-']
    assert fig.axes[-1].get_yticklabels()[-1].get_text() == fields[-1]
    table = fig.axes[-1]
    assert [text.get_text() for text in table.texts
            if text.get_position()[1] == table.get_yticks()[-1]] == ['6', '0']


def test_report_assist_speed_cells_only_apply_to_bci(tmp_path):
    from bci_data_analysis_gui.control_comparison import figure
    from bci_data_analysis_gui.core.run_axis import report_run_axes
    from bci_data_analysis_gui.sections.s13_online_behavior_v1.rolling_bps import grid_run_figure

    rows = []
    for number, (bci, assist_enabled, speed) in enumerate(
            [(False, True, 50), (False, True, 100), (False, True, 200), (False, False, 200),
             (True, True, 200), (True, False, 200)], 1):
        folder = make_run(tmp_path, '20261205', number, bci=bci)
        path = folder / 'task_config.json'
        config = json.loads(path.read_text())
        config['CONTROL'].update(BCI_TARGET_ASSIST_ENABLED=assist_enabled, BCI_TARGET_ASSIST_SPEED=speed)
        path.write_text(json.dumps(config))
        rows.append(dict(date='2026-12-05', run=str(number), plot_id=str(number),
                         run_folder=str(folder), run_key=str(folder), mode='grid',
                         control='BCI' if bci else 'Joystick',
                         bps_median=3, bps_q1=2, bps_q3=4, bps_peak=5))

    def assist_cells(table):
        labels = [label.get_text() for label in table.get_yticklabels()]
        row_index = labels.index('辅助速度')
        return [text.get_text() for text in table.texts if text.get_position()[1] == row_index]

    with report_run_axes([]):
        mixed = figure(rows, None, 'Report')
    _, offline = grid_run_figure(rows[:4], online=False, show_assist=True)
    assert assist_cells(mixed.axes[-1].child_axes[0]) == ['-', '-', '-', '-', '200', 'Off']
    assert assist_cells(offline.axes[-1]) == ['-', '-', '-', '-']


def test_daily_statistics_group_by_day_paradigm_and_control():
    from bci_data_analysis_gui.control_comparison import daily_figure, daily_rows

    row = dict(date='2026-12-02', mode='grid', control='BCI', status='ok', config_key='a')
    samples = {
        'a': {'bps': [2], 'ttt': [1]},
        'b': {'bps': [4, 4, 8], 'ttt': [2, 3, 4]},
        'c': {'bps': [1, 2], 'ttt': [1]},
        'd': {'bps': [3], 'ttt': [1]},
        'e': {'bps': [3], 'ttt': [1]},
    }
    daily = daily_rows([row, dict(row, config_key='b'), dict(row, config_key='c', mode='centerout'),
                        dict(row, config_key='d', control='Joystick'),
                        dict(row, config_key='e', date='2026-12-01'),
                        dict(row, status='missing_trials')], samples=samples)
    assert len(daily) == 4
    bci_grid = next(r for r in daily if r['date'] == row['date'] and r['mode'] == 'grid' and r['control'] == 'BCI')
    assert bci_grid['n_runs'] == 2
    assert bci_grid['samples'] == {'bps': [2, 4, 4, 8], 'ttt': [1, 2, 3, 4]}
    assert next(r for r in daily if r['mode'] == 'centerout')['samples'] == samples['c']
    fig = daily_figure(daily)
    assert [label.get_text() for label in fig.legends[0].get_texts()] == ['离线摇杆', '脑控', '当日最高 BPS']
    assert [tuple(p.get_offsets()[0]) for p in fig.axes[0].collections] == [(0.8, 3), (0.2, 3), (1.2, 8)]
    assert len(fig.axes[0].patches) == 3


def test_report_variants_cover_each_behavior_category(tmp_path, monkeypatch):
    from bci_data_analysis_gui import control_comparison as cc
    from bci_data_analysis_gui.core.run_axis import report_run_axes

    rows = []
    samples = {}
    for mode in ('grid', 'centerout'):
        for control, dwell, assist in [('BCI', .01, True), ('BCI', .01, False),
                                       ('BCI', .1, False), ('Joystick', .01, True)]:
            key = str(len(rows))
            rows.append(dict(config_key=key, date='2026-12-05', mode=mode, run=key, plot_id=key,
                             run_folder=str(tmp_path / key),
                             control=control, status='ok', dwell_s=dwell, bci_target_assist_enabled=assist))
            samples[key] = dict(bps=[1, 2, 3], ttt=[.5, 1, 1.5])

    counts = {}

    def save(fig, path, _font):
        counts[path.relative_to(tmp_path).as_posix()] = len(fig.axes[0].patches)
        assert fig.axes[0].collections
        fig.clear()
        return path

    monkeypatch.setattr(cc, '_save_summary_plot', save)
    for supplementary in (False, True):
        with report_run_axes([]):
            variants = cc.export_report_variants(rows, tmp_path, 100, samples=samples, supplementary=supplementary)
        assert list(variants) == ['Dwell_0p01s', 'BCI_Assist_Off', 'Dwell_0p01s_BCI_Assist_Off']
        for (key, variant), count in zip(variants.items(), (6, 6, 4), strict=True):
            figures, = variant['pngs'].values()
            # Default: all-runs and by-day figures next to the unfiltered ones.
            assert figures[:2] == [f'{BEHAVIOR}/all_runs_BCI_Joystick_BPS_TTT_{key}.png',
                                   f'{BEHAVIOR}/by_day_BCI_Joystick_BPS_TTT_{key}.png']
            assert counts[figures[0]] == count  # one box per kept run
            assert len(figures) == (3 if supplementary else 2)  # + one per-day figure
            assert all(Path(f).parent == Path(BEHAVIOR, SUPPLEMENTARY) for f in figures[2:])
