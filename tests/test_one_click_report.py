"""Report selection, queue isolation, cache reuse and PNG collection."""
import json
from pathlib import Path
import queue

import pytest

from bci_data_analysis_gui import storage, worker
from bci_data_analysis_gui import config as C
from bci_data_analysis_gui.core.catalog import Recording
from bci_data_analysis_gui.core.filters import TrialFilter
from bci_data_analysis_gui.gui.task_queue import TaskQueue
from bci_data_analysis_gui.report_layout import BEHAVIOR, SUPPLEMENTARY
from bci_data_analysis_gui.reporting import CATEGORIES, SPATIAL_CATEGORIES, filter_report_recordings, report_plan
from bci_data_analysis_gui.sections.base import SectionResult, new_figure


@pytest.fixture
def report_request(tmp_path, monkeypatch):
    from PIL import Image
    reference=tmp_path/'BGA_shank_projection.png'
    Image.new('RGB',(60,40),'white').save(reference)
    monkeypatch.setattr(C,'BGA_SHANK_PROJECTION',reference)
    recordings = []
    for i, (mode, online) in enumerate((('centerout', False), ('grid', False),
                                       ('centerout', True), ('grid', True)), 1):
        path = tmp_path / f'run-{i}.xdf'
        path.write_bytes(bytes([i]))
        recordings.append(Recording(path, path.name, f'2026-11-0{i}', mode, online, str(i)))
    lookup = {str(r.path): r for r in recordings}
    monkeypatch.setattr(worker, 'describe', lambda path, root: lookup[str(path)])
    jobs, report = report_plan(recordings, lambda section: section.defaults(),include_run_exports=True,
                               include_supplementary=True)
    report['root'] = str(tmp_path / 'reports')
    request = dict(data_root=str(tmp_path), output_root=str(tmp_path / 'normal-results'),
                   criteria=TrialFilter().to_dict(), font_percent=120, report=report,
                   jobs=[dict(section=s.id, version=s.version, recordings=[str(r.path) for r in recs],
                              params=s.resolve_params(raw)) for s, recs, raw in jobs])
    return request, recordings


def test_neural_report_selection_keeps_exactly_fifty_trials(tmp_path, monkeypatch):
    from bci_data_analysis_gui.core import behavior
    from bci_data_analysis_gui.core.session import Session

    recordings = []
    for run in ('049', '050', '051'):
        path = tmp_path / f'run-{run}-Grid-offline' / 'recording.xdf'
        path.parent.mkdir()
        if run != '051':
            path.touch()
        recordings.append(Recording(path, path.name, '2026-11-23', 'grid', False, run))

    monkeypatch.setattr(Session, 'load', staticmethod(lambda recording: recording))
    monkeypatch.setattr(behavior, 'collect',
                        lambda recording: ([None] * int(recording.run), 'XDF event markers', None))

    selected, excluded = filter_report_recordings(recordings)

    assert selected == [recordings[1]]
    assert [item['reason'] for item in excluded] == ['Trial 数不足 50', '没有可用 XDF 或行为 CSV']


def test_csv_only_report_selection_and_queue(tmp_path):
    from bci_data_analysis_gui.reporting import report_behavior_candidates, select_report_runs

    day = tmp_path / '20261205'
    for number, count in [(1, 49), (2, 50)]:
        folder = day / f'run-{number:03}-Grid-online'
        folder.mkdir(parents=True)
        (folder / 'trials.csv').write_text('task_mode,session_timestamp_iso,trial_num_overall\n'
                                           + ''.join(f'grid,2026-12-05T11:00:00,{i}\n' for i in range(1, count+1)))
    candidates = report_behavior_candidates(tmp_path, [], [], date_range=('2026-12-05', '2026-12-05'))
    recordings, folders, run_filter = select_report_runs([], behavior_candidates=candidates)
    assert not recordings and not folders[False]
    assert len(folders[True]) == 1 and Path(folders[True][0]).name == 'run-002-Grid-online'
    assert [r['trials'] for r in run_filter['behavior_only']] == [50]
    assert [r['trials'] for r in run_filter['excluded']] == [49]
    jobs, report = report_plan(recordings, lambda s: s.defaults(), online_behavior_folders=folders[True])
    assert not jobs and report['name'] == '2026-12-05_from_2026-12-05_1runs'
    item, = TaskQueue(queue.Queue()).submit(dict(report=report, jobs=[]), None)
    assert item.job['recordings'] == folders[True]


def test_compact_report_preserves_axes_and_typography():
    from bci_data_analysis_gui.core.style import compact_report_layout, finish_figure

    fig = new_figure(10, 7)
    upper, lower = fig.subplots(2, 1)
    upper.set(ylabel='BPS', title='Upper summary')
    lower.set(ylabel='TTT', title='Lower summary')
    with compact_report_layout():
        finish_figure(fig)
    assert fig.get_figheight() < 7
    assert [ax.get_ylabel() for ax in fig.axes] == ['BPS', 'TTT']
    assert upper.yaxis.label.get_fontsize() == 14
    assert upper.get_position().y0 > lower.get_position().y1


def test_report_run_table_aligns_with_data_and_map_columns():
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from bci_data_analysis_gui.core.crossday import recording_ticks
    from bci_data_analysis_gui.core.run_axis import report_run_axes
    from bci_data_analysis_gui.sections.x01_channel_stability_v1.section import SECTION

    positions = range(4)
    labels = [f'11-{23 + i // 2} · offline · Grid · run-{i + 1:03d}-Grid-offline' for i in positions]
    with report_run_axes([]):
        fig = new_figure(10, 6)
        ax = fig.subplots()
        ax.plot(positions, positions)
        recording_ticks(ax, positions, labels)
        fig.supxlabel('Caption below the table')
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        renderer = canvas.get_renderer()
        table, = ax.child_axes
        assert fig._supxlabel.get_window_extent(renderer).y1 < table.get_window_extent(renderer).y0
        assert [label.get_text() for label in ax.get_xticklabels()] == []
        np.testing.assert_allclose(
            [table.transData.transform((i, 0))[0] for i in positions],
            [ax.transData.transform((i, 0))[0] for i in positions],
        )

        fig = SECTION.maps(None, {'max': np.zeros((4, 1024))}, labels, {'map_quantity': 'max_code'})
        FigureCanvasAgg(fig).draw()
        *map_axes, table = fig.axes
        for panel, cell in zip(map_axes, [text for text in table.texts if text.get_position()[1] == 1]):
            center = panel.transAxes.transform((.5, 0))[0]
            assert table.transData.transform(cell.get_position())[0] == pytest.approx(center)


def test_report_plan_and_queue_keep_one_frozen_report(report_request):
    request, recordings = report_request
    lookup = {str(r.path): r for r in recordings}
    for job, category in zip(request['jobs'], request['report']['categories']):
        selected = [lookup[path] for path in job['recordings']]
        if category == CATEGORIES[4]:
            assert all(not r.online for r in selected)
    # Online behavior is summarized only by the BCI / joystick comparison: no X08 / S13 jobs.
    assert not {job['section'] for job in request['jobs']} & {'x08', 's13'}
    assert BEHAVIOR not in request['report']['categories']
    manager = TaskQueue(queue.Queue())
    added = manager.submit(request, None)
    assert len(added) == 1 and len(added[0].request['jobs']) == len(request['jobs'])
    assert not manager.submit(request, None)
    request['report']['name'] = 'changed'
    assert added[0].request['report']['name'] == '2026-11-04_from_2026-11-01_4runs'
    assert added[0].label == '一键报告 · 2026-11-04_from_2026-11-01_4runs'


def test_worker_reports_missing_selected_layout_to_gui(report_request, tmp_path, monkeypatch):
    request, _ = report_request
    request['layout_path'] = str(tmp_path / 'missing.xlsx')
    events = []
    monkeypatch.setattr(worker, 'emit', lambda event, **values: events.append((event, values)))
    assert worker.run(request) == 1
    assert events[0][0] == 'error' and 'missing.xlsx' in events[0][1]['message']
    assert events[-1] == ('done', {'failures': 1})


def seed_cache(request):
    planned, errors = worker.plan(request)
    assert not errors
    source_pngs = {}
    for job in planned:
        sid = job['section'].id
        title = 'Online Behavior by Block' if sid == 's13' else 'Source figure'
        if sid == 'x08':
            task = 'CO8' if job['recordings'][0].task_mode == 'centerout' else 'Grid'
            title = f'Online {task} Run Rolling BPS ' + ('Summary' if task == 'Grid' else 'Median and IQR')
        fig = new_figure(2, 1)
        fig.subplots().plot([0, 1], [0, 1])
        result = SectionResult()
        result.add_figure(title, fig, method='test input')
        if sid == 'x01':
            from bci_data_analysis_gui.sections.x01_channel_stability_v1.chip_layout import append_chip_layout
            append_chip_layout(result)
        if sid == 'x08' and task == 'CO8':
            peak = new_figure(2, 1)
            peak.subplots().plot([0, 1], [0, 1])
            result.add_figure(f'Online {task} Run Rolling BPS Peak', peak, method='test input')
        if sid == 's16':
            rec = job['recordings'][0]
            result.summary.update(date=rec.date, run=rec.run_name, task=rec.task_mode, online=rec.online,
                                  recording=rec.label, trials=0, blocks=0, signal_channels=5,
                                  reason='Insufficient trials', dsnr=None)
        if sid == 's10':
            result.summary.update(n_trials=64, ridge_r2_mean=.5, ridge_r2_mean_ci=[.4, .6],
                                  velocity_kf_r2_mean=.7, velocity_kf_r2_mean_ci=[.65, .75])
        if sid == 's13':
            result.tables['block_metrics'] = [
                dict(block=i, attempts=20, successes=18, bps=1.2, success_pct=90,
                     rt_median_s=2, rt_q1_s=1.5, rt_q3_s=2.5) for i in (1, 2)
            ]
        record = storage.save_result(result, job['folder'], job['signature'], job['inputs'],
                                     job['section'], job['recordings'])
        for item in record['figures']:
            path = job['folder'] / item['files']['png']
            source_pngs[path] = path.read_bytes()
        fig.clear()
    return source_pngs


def test_report_cached_sources_copies_and_derivatives_preserve_originals(report_request, monkeypatch):
    request, _ = report_request
    sources = seed_cache(request)
    monkeypatch.setattr(worker, 'get_session', lambda r: pytest.fail('cache hit must not recompute'))
    events = []
    monkeypatch.setattr(worker, 'emit', lambda event, **values: events.append(dict(event=event, **values)))
    assert worker.run(request) == 0
    completed = [e for e in events if e['event'] == 'complete']
    assert len(completed) == 1
    folder = Path(completed[0]['folder'])
    assert folder.name == '2026-11-04_from_2026-11-01_4runs_v1'
    # The fixture's recordings are not in run folders, so there is no BCI / joystick comparison (03).
    assert {p.name for p in folder.iterdir() if p.is_dir()} == set(CATEGORIES + SPATIAL_CATEGORIES + ('08_dSNR',)) - {BEHAVIOR}
    assert len(list((folder/'08_dSNR'/'runs').glob('*.png'))) == 4
    manifest = json.loads((folder / 'report.json').read_text(encoding='utf-8'))
    assert manifest['complete'] and not manifest['failures']
    assert manifest['run_count'] == 4 and manifest['recording_count'] == 4
    assert manifest['report_version'] == 1
    assert manifest['folder_name'] == folder.name
    copied = [folder / p for entry in manifest['sources'] for p in entry['pngs']]
    # Single-run sections only compute tables; their figures are not part of the report.
    planned, _ = worker.plan(request)
    cross = [p for p in sources if any(p.is_relative_to(j['folder']) for j in planned if j['section'].mode == 'cross')]
    assert len(copied) == len(cross)
    assert all(not s['pngs'] for s in manifest['sources'] if s['section'] in ('s05', 's14', 's10'))
    assert all(path.read_bytes() == original for path, original in sources.items())
    assert all(path.read_bytes() in sources.values() for path in copied)
    assert (folder / CATEGORIES[4] / 'Velocity.png').is_file()
    assert not list((folder / CATEGORIES[1]).glob('*BGA_Chip_Layout_Mapping.png'))
    assert list((folder / CATEGORIES[1] / SUPPLEMENTARY).glob('*BGA_Chip_Layout_Mapping.png'))
    assert not (folder / BEHAVIOR / '在线脑控').exists() and not (folder / BEHAVIOR / '离线摇杆').exists()
    assert worker.run(request) == 0
    assert (folder.parent / (folder.name.removesuffix('_v1') + '_v2') / 'report.json').is_file()
    assert (folder / 'report.json').is_file()


def test_report_partial_failure_keeps_other_categories(report_request, monkeypatch):
    request, _ = report_request
    seed_cache(request)
    # Invalidate one input's cached result. The worker must report that failure and keep going.
    planned, _ = worker.plan(request)
    failed = next(job for job in planned if job['section'].id == 'x02')
    (failed['folder'] / 'result.json').unlink()
    monkeypatch.setattr(worker, 'get_session', lambda r: (_ for _ in ()).throw(RuntimeError('test failure')))
    events = []
    monkeypatch.setattr(worker, 'emit', lambda event, **values: events.append(dict(event=event, **values)))
    assert worker.run(request) == 1
    assert not any(e['event'] == 'complete' for e in events)
    error, = [e for e in events if e['event'] == 'error']
    folder = Path(error['folder'])
    manifest = json.loads((folder / 'report.json').read_text(encoding='utf-8'))
    assert not manifest['complete'] and len(manifest['failures']) == 1
    assert (folder / CATEGORIES[4] / 'Velocity.png').is_file()
    assert list((folder / CATEGORIES[1] / SUPPLEMENTARY).glob('X01_*.png'))  # X01 kept despite the X02 failure


def test_report_counts_multiple_xdf_in_one_run_once(tmp_path):
    folder = tmp_path / '20261106' / 'run-002-CO8-online'
    early = Recording(folder / 'xdf/early.xdf', 'early.xdf', '2026-11-06', 'centerout', True, '002')
    main = Recording(folder / 'xdf/main.xdf', 'main.xdf', '2026-11-06', 'centerout', True, '002')
    split = Recording(tmp_path / '20261106/run-002-a-CO8-online/xdf/split.xdf',
                      'split.xdf', '2026-11-06', 'centerout', True, '002-a')
    _, report = report_plan([early, main, split], lambda section: section.defaults())
    assert report['run_count'] == 2
    assert report['recording_count'] == 3
    assert report['name'] == '2026-11-06_from_2026-11-06_2runs'
    assert report['include_run_exports'] is False


def test_summary_only_report_uses_cached_run_data_but_exports_no_run_figures(report_request,monkeypatch):
    request,_=report_request
    seed_cache(request)
    request['report']['include_run_exports']=False
    request['report']['include_supplementary']=False
    monkeypatch.setattr(worker,'get_session',lambda r:pytest.fail('summary must reuse valid full caches'))
    events=[]
    monkeypatch.setattr(worker,'emit',lambda event,**values:events.append(dict(event=event,**values)))
    assert worker.run(request)==0
    root=Path(next(e['folder'] for e in events if e['event']=='complete'))
    images=list(root.rglob('*.png'));assert images
    assert not any({'summary_all_runs','summary_by_day',SUPPLEMENTARY} & set(p.relative_to(root).parts) for p in images)
    assert not list(root.rglob('runs'))
    assert len(list((root/'08_dSNR').glob('*.png'))) == 7
    manifest=json.loads((root/'report.json').read_text(encoding='utf-8'))
    assert manifest['include_run_exports'] is False
    assert all(not s['pngs'] for s in manifest['sources'] if s['section'] in ('s05','s14','s10','s13'))


def test_cold_summary_cache_is_separate_from_full_figure_cache(report_request):
    request,_=report_request
    full,errors=worker.plan(request);assert not errors
    brief,errors=worker.plan(dict(request,report_summary_only=True));assert not errors
    for a,b in zip(full,brief):
        if a['section'].mode=='single':
            assert a['signature']!=b['signature']
            assert b['inputs']['figure_export']=='tables_only'
        else:assert a['signature']==b['signature']


def test_reports_reuse_pool_when_original_single_cache_is_removed(report_request,monkeypatch):
    import shutil
    request,_=report_request;seed_cache(request)
    assert worker.run(request)==0
    jobs,errors=worker.plan(request);assert not errors
    base=Path(request['output_root']).resolve()
    for j in jobs:
        if j['section'].mode=='single':
            assert j['folder'].resolve().is_relative_to(base)
            shutil.rmtree(j['folder'])
    monkeypatch.setattr(worker,'get_session',lambda r:pytest.fail('must load preserved run from shared pool'))
    assert worker.run(request)==0


def test_exclude_run_drops_only_the_named_runs_and_rejects_typos(tmp_path):
    from bci_data_analysis_gui.reporting import exclude_report_runs

    day = tmp_path / '20261210'
    recordings = [Recording(day / f'run-00{n}-Grid-online/xdf/rec-001-spike.xdf', f'r{n}', '2026-12-10',
                            'grid', True, f'00{n}') for n in (1, 2)]
    csv_only = str(day / 'run-006-Grid-online')
    kept, candidates, excluded = exclude_report_runs(recordings, [csv_only], ['20261210/run-2', '20261210/run-006'])
    assert kept == recordings[:1] and candidates == []
    assert [Path(e['run']).name for e in excluded] == ['run-002-Grid-online', 'run-006-Grid-online']
    with pytest.raises(ValueError, match='没有匹配'):
        exclude_report_runs(recordings, [], ['20261210/run-009'])
    with pytest.raises(ValueError, match='YYYYMMDD'):
        exclude_report_runs(recordings, [], ['run-002'])
