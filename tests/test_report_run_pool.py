from pathlib import Path
import csv,json,os
from datetime import datetime,timedelta
import numpy as np
from bci_data_analysis_gui.report_run_pool import RunPool,file_inputs


def test_section_keeps_computation_by_date_and_run_and_discards_figures(tmp_path):
    from bci_data_analysis_gui import storage
    source=tmp_path/'source';(source/'tables').mkdir(parents=True);(source/'figures').mkdir()
    (source/'tables/channels.csv').write_text('channel,value\n0,3\n')
    (source/'figures/tuning.png').write_bytes(b'plot')
    record=dict(section='s05',signature='source-signature',tables={'channels':'tables/channels.csv'},
                figures=['figures/tuning.png'],digests={p:storage.file_digest(source/p) for p in ('tables/channels.csv','figures/tuning.png')})
    original=json.dumps(record);(source/'result.json').write_text(original,encoding='utf-8')
    pool=RunPool(tmp_path/'individual_runs')
    job=dict(section='s05',recordings=[str(tmp_path/'20261120/run-001-Grid-offline/xdf/rec-001-spike.xdf')])
    entry=pool.section(dict(folder=str(source),record=record,job=job),'06_方向调谐_S05')
    assert entry.relative_to(pool.root).parts[:4]==('计算','20261120','run-001-Grid-offline','section_s05')
    updated=json.loads((entry/'result.json').read_text(encoding='utf-8'))
    assert updated['tables']['channels']=='data/tables/channels.csv'
    assert not list(pool.root.rglob('*.png')) and not (pool.root/'绘图').exists()
    assert (source/'figures/tuning.png').read_bytes()==b'plot'
    assert (source/'result.json').read_text(encoding='utf-8')==original
    assert pool._valid(entry)


def test_pool_reuses_valid_artifacts_and_reports_share_storage(tmp_path):
    pool=RunPool(tmp_path/'individual_runs');calls=[]
    def build(folder):
        calls.append(1);(folder/'values.csv').write_text('original')
        return {'values':[0,float('nan'),3]}
    data,entry,hit=pool.get('BGA','run-001',{'source':'a'},build)
    assert not hit and np.isnan(data['values'][1])
    first=pool.publish(entry,tmp_path/'report1')[0]
    other=RunPool(pool.root)
    _,again,hit=other.get('BGA','run-001',{'source':'a'},lambda p:(_ for _ in ()).throw(AssertionError('must not recompute')))
    second=other.publish(again,tmp_path/'report2')[0]
    assert hit and len(calls)==1 and os.path.samefile(first,second)
    assert first.stat().st_nlink>=3
    _,changed,hit=pool.get('BGA','run-001',{'source':'b'},build)
    assert not hit and changed!=entry
    forced=RunPool(pool.root,refresh=True)
    def rebuild(folder):(folder/'values.csv').write_text('rebuilt');return {}
    forced.get('BGA','run-001',{'source':'a'},rebuild)
    assert first.read_text()=='original' and (entry/'data/values.csv').read_text()=='rebuilt'


def test_old_entries_stay_valid_without_their_drawings(tmp_path):
    pool=RunPool(tmp_path/'pool')
    def build(folder):(folder/'x.csv').write_text('1');return {}
    _,entry,_=pool.get('data','run',{'a':1},build)
    manifest=json.loads((entry/'entry.json').read_text(encoding='utf-8'))
    manifest['figures']={'figures/old.png':dict(path='绘图/20261209/run/old.png',sha256='0')}
    (entry/'entry.json').write_text(json.dumps(manifest),encoding='utf-8')
    assert pool._valid(entry)


def test_pool_rebuilds_corruption_and_source_edits_change_key(tmp_path):
    source=tmp_path/'input.csv';source.write_text('first')
    pool=RunPool(tmp_path/'pool');calls=[]
    def build(folder):calls.append(1);(folder/'result.csv').write_text('verified');return {}
    key=file_inputs({'input':source});_,entry,_=pool.get('data','run',key,build)
    (entry/'data/result.csv').write_text('corrupted')
    _,_,hit=pool.get('data','run',key,build)
    assert not hit and len(calls)==2
    source.write_text('second')
    _,new,hit=pool.get('data','run',file_inputs({'input':source}),build)
    assert not hit and new!=entry


def test_behavior_pool_reuses_run_data_across_reports(tmp_path,monkeypatch):
    from bci_data_analysis_gui.control_comparison import collect
    from bci_data_analysis_gui.core import behavior
    run=tmp_path/'20261120/run-001-Grid-offline';run.mkdir(parents=True)
    (run/'task_config.json').write_text(json.dumps({'GRID_TASK':{'GRID_ROWS':8,'GRID_COLS':8}}))
    start=datetime(2026,11,20)
    with (run/'trials.csv').open('w',newline='') as f:
        fields=['task_mode','session_timestamp_iso','trial_num_overall','block_num','outcome','trial_start_iso','acquisition_iso','trial_duration_sec']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i in range(7):
            t=start+timedelta(seconds=10*i)
            w.writerow(dict(task_mode='grid',session_timestamp_iso=str(start),trial_num_overall=i+1,block_num=1,outcome='acquired',trial_start_iso=t.isoformat(),acquisition_iso=(t+timedelta(seconds=10)).isoformat(),trial_duration_sec=10))
    for i in range(2):
        if i:monkeypatch.setattr(behavior,'_from_csv',lambda *a,**k:(_ for _ in ()).throw(AssertionError('must reuse cached run data')))
        work=tmp_path/f'report{i}';work.mkdir();pool=RunPool(tmp_path/'pool')
        row,=collect([run],pool)['rows']
        assert row['rt_median_s']==10
        assert pool.events[0]['cached']==bool(i)
        assert pool.events[0]['folder'].startswith(str(pool.root/'计算'/'20261120'/'run-001-Grid-offline'))


def test_bga_pool_skips_xdf_loading_on_second_report(tmp_path,monkeypatch):
    from bci_data_analysis_gui import report_bga as module
    run=tmp_path/'20261120/run-001-Grid-offline';run.mkdir(parents=True)
    xdf=run/'first.xdf';xdf.write_bytes(b'test')
    mapping=tmp_path/'layout.xlsx';mapping.write_bytes(b'layout')
    layout=dict(source=str(mapping),bga_position=np.column_stack([np.arange(1024)%30+1,np.arange(1024)//30+1]),position=np.column_stack([np.arange(1024)//8,np.arange(1024)%8]))
    monkeypatch.setattr(module,'read_layout',lambda *a:layout)
    stream={'info':{'desc':[{'channel_ids':['1,4,8']}]},'time_series':np.array([[0,1,3]]),'time_stamps':[1.]}
    monkeypatch.setattr(module,'load_streams',lambda p:({'spike_counts':stream},[]))
    report=dict(recordings=[{'path':str(xdf)}])
    for i in range(2):
        if i:monkeypatch.setattr(module,'load_streams',lambda *a:(_ for _ in ()).throw(AssertionError('must not reread XDF')))
        work=tmp_path/f'report{i}';work.mkdir();pool=RunPool(tmp_path/'pool')
        result=module.render_daily_bga(work,report,pool=pool)
        assert result['days'][0]['transmitted_channels']==3
        assert (work/result['days'][0]['files']['png']).is_file()
    assert not (pool.root/'绘图').exists()


def test_bga_draws_only_last_day_first_filtered_run(tmp_path,monkeypatch):
    from matplotlib.figure import Figure
    from bci_data_analysis_gui import report_bga as module
    from bci_data_analysis_gui.report_layout import CATEGORIES
    paths=[]
    for day,run in (('20261208','run-001-Grid-offline'),('20261209','run-001-Grid-offline'),('20261209','run-002-Grid-online')):
        folder=tmp_path/day/run;folder.mkdir(parents=True);(folder/'rec.xdf').write_bytes(b'test');paths.append(folder/'rec.xdf')
    layout=dict(source=str(tmp_path/'layout.xlsx'),bga_position=np.column_stack([np.arange(1024)%30+1,np.arange(1024)//30+1]),position=np.column_stack([np.arange(1024)//8,np.arange(1024)%8]))
    (tmp_path/'layout.xlsx').write_bytes(b'layout')
    monkeypatch.setattr(module,'read_layout',lambda *a:layout)
    stream={'info':{'desc':[{'channel_ids':['1,4,8']}]},'time_series':np.array([[0,1,3]]),'time_stamps':[1.]}
    monkeypatch.setattr(module,'load_streams',lambda p:({'spike_counts':stream},[]))
    monkeypatch.setattr(Figure,'savefig',lambda self,path,**k:Path(path).write_bytes(b'figure'))
    # run-001 of the last day did not pass the trial filter: only run-002 is in the selection.
    report=dict(recordings=[{'path':str(paths[0])},{'path':str(paths[2])}],run_filter={})
    work=tmp_path/'report';work.mkdir()
    result=module.render_daily_bga(work,report)
    day,=result['days']
    assert day['date']=='20261209' and Path(day['run_folder']).name=='run-002-Grid-online'
    assert sorted(p.name for p in (work/CATEGORIES[1]).iterdir())==sorted(
        [f'BGA_20261209_first_run.{e}' for e in ('csv','pdf','png','svg')]+[f'Shank_20261209_first_run.{e}' for e in ('pdf','png','svg')])


def test_spatial_drawings_reuse_run_plots_and_redraw_only_changed_run(tmp_path,monkeypatch):
    from matplotlib.figure import Figure
    from bci_data_analysis_gui import report_spatial as module
    from bci_data_analysis_gui.report_drawings import Drawings
    from bci_data_analysis_gui.report_layout import SPATIAL_CATEGORIES
    monkeypatch.setattr(module,'sites_figure',lambda *a,**k:Figure())
    monkeypatch.setattr(module,'profile_figure',lambda *a,**k:Figure())
    monkeypatch.setattr(Figure,'savefig',lambda *a,**k:None)
    monkeypatch.setattr(Drawings,'image',lambda self,fig,**kwargs:None)
    monkeypatch.setattr(Drawings,'save',lambda self,path,rows:Path(path).write_bytes(b'figure'))
    entries=[]
    for sid in ('s05','s14'):
        run=tmp_path/'data/20261205'/f'run-00{1 if sid=="s05" else 2}-Grid-offline';run.mkdir(parents=True)
        folder=tmp_path/sid;folder.mkdir()
        name='anova_channels' if sid=='s05' else 'channel_weights'
        text=('electrode,active,tested,significant\n1,True,True,True\n' if sid=='s05' else
              'channel_0based,transmitted,vx,vy,norm,event_hz\n0,True,1,2,3,4\n')
        (folder/'table.csv').write_text(text)
        entries.append(dict(job={'section':sid,'recordings':[str(run/'rec.xdf')]},folder=str(folder),record={'summary':{'recording':sid,'decoder':'ridge','weight_basis':'per_SD'},'tables':{name:'table.csv'}}))
    recordings=[dict(path=entry['job']['recordings'][0],date='2026-12-05',label=entry['job']['section']) for entry in entries]
    expected={f'{SPATIAL_CATEGORIES[0]}/by_runs/2026-12-05_run-001-Grid-offline_S05_tuning.png',
              f'{SPATIAL_CATEGORIES[0]}/by_days/2026-12-05_S05_tuning_mean.png',
              f'{SPATIAL_CATEGORIES[1]}/by_runs/2026-12-05_run-002-Grid-offline_S14_weighting.png',
              f'{SPATIAL_CATEGORIES[1]}/by_days/2026-12-05_S14_weighting_mean.png'}
    for i in range(3):
        if i==2:
            source=tmp_path/'s05/table.csv';source.write_text(source.read_text().replace('True,True,True','True,True,False'))
        work=tmp_path/f'report{i}';work.mkdir();drawings=Drawings(tmp_path/'pool',100)
        module.render_report_spatial(work,entries,dict(recordings=recordings),100,lambda *a,**k:None,drawings=drawings)
        drawings.manifest()
        assert set(drawings.drawn)==(expected if i==0 else set() if i==1 else {p for p in expected if 'S05' in p}),i
        assert all((drawings.root/p).is_file() for p in expected)


def test_daily_spatial_panel_geometry_and_untested_sites(tmp_path, monkeypatch):
    from PIL import Image
    from bci_data_analysis_gui import report_drawings as dr
    from bci_data_analysis_gui.core.style import compact_report_layout

    monkeypatch.setattr(dr, 'DPI', 50)
    drawings = dr.Drawings(tmp_path, 100)
    layout = dict(position=np.array([(i, j) for i in range(128) for j in range(8)]))
    date = '2026-12-09'
    rec = dict(date=date, path=str(tmp_path/'run-001-Grid-online/xdf/rec.xdf'), label='run-001')
    label = 'run-001-' + 'long-label-' * 9
    runs = [('s05', rec, [dict(channel_0based=0, tested=False, tuning=1)], label),
            ('s14', rec, [dict(channel_0based=0, vx=1, vy=2, norm=3)], label)]
    daily = {(sid, date): ({'mean': np.zeros((1024, n))}, 1) for sid, n in [('s05', 1), ('s14', 3)]}
    with compact_report_layout():
        dr.spatial(drawings, layout, {}, runs, daily, 'velocity / Hz', lambda *a, **kw: None)
    assert not drawings.failures
    for category, panels in zip(dr.SPATIAL_CATEGORIES, (1, 3)):
        files = sorted((drawings.root/category).rglob('*.png'))
        assert len(files) == 2
        with Image.open(files[0]) as day, Image.open(files[1]) as run:
            assert day.size == run.size == (500 * panels, 584)
            # Compare axis labels and ticks, excluding the heatmap and title.
            for box in [(0, 60, 59, 535), (60, 530, 400, 584)]:
                assert day.crop(box).tobytes() == run.crop(box).tobytes()
            if panels == 1:
                assert run.getpixel((80, 523)) == (214, 212, 207)
