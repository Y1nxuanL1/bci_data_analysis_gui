from pathlib import Path
import numpy as np
from bci_data_analysis_gui.report_bga import first_run,first_run_status,first_usable_run


def test_first_run_is_not_replaced_by_later_recorded_run(tmp_path):
    first=tmp_path/'run-001-Grid-offline';first.mkdir()
    later=tmp_path/'run-002-Grid-offline';later.mkdir();(later/'later.xdf').write_bytes(b'later')
    assert first_run(tmp_path)==first
    values,info=first_run_status(first)
    assert info['status']=='no_xdf' and np.isnan(values).all()


def test_daily_selection_skips_missing_and_broken_xdf_and_accepts_zero_codes(tmp_path,monkeypatch):
    from bci_data_analysis_gui import report_bga
    for i in range(1,5):(tmp_path/f'run-{i:03d}-Grid-offline').mkdir()
    for i in (2,3,4):(tmp_path/f'run-{i:03d}-Grid-offline/data.xdf').write_bytes(b'xdf')
    calls=[]
    def read(path):
        calls.append(path.parent.name)
        if '002' in path.parent.name:raise ValueError('corrupt')
        return {'spike_counts':{'info':{'desc':[{'channel_ids':['1,3']}]},'time_series':np.zeros((2,2)),'time_stamps':[1.,2.]}},[]
    monkeypatch.setattr(report_bga,'load_streams',read)
    folder,values,info,_,skipped=first_usable_run(tmp_path)
    assert folder.name=='run-003-Grid-offline' and info['status']=='ok'
    assert values[0]==values[2]==0
    assert [r['status'] for r in skipped]==['no_xdf','unavailable']
    assert calls==['run-002-Grid-offline','run-003-Grid-offline']


def test_daily_selection_reports_unavailable_only_after_checking_all_runs(tmp_path):
    for i in (1,2):(tmp_path/f'run-{i:03d}-Grid-offline').mkdir()
    folder,values,info,_,skipped=first_usable_run(tmp_path)
    assert folder.name=='run-001-Grid-offline'
    assert info['status']=='no_xdf' and np.isnan(values).all() and len(skipped)==2


def test_daily_selection_respects_explicit_run_scope(tmp_path,monkeypatch):
    from bci_data_analysis_gui import report_bga
    first=tmp_path/'run-001-Grid-offline';second=tmp_path/'run-002-Grid-offline'
    for folder in (first,second):folder.mkdir();(folder/'data.xdf').write_bytes(b'xdf')
    calls=[]
    def status(folder):
        calls.append(folder)
        return np.zeros(1024),dict(status='ok')
    monkeypatch.setattr(report_bga,'first_run_status',status)
    selected,*_=first_usable_run(tmp_path,allowed_folders=[second])
    assert selected==second and calls==[second]


def test_spike_only_run_uses_explicit_channel_identity_and_zero_is_observed(tmp_path,monkeypatch):
    from bci_data_analysis_gui import report_bga
    path=tmp_path/'spikes.xdf';path.write_bytes(b'spike-only')
    stream={'info':{'desc':[{'channel_ids':['3,1']}]},'time_series':np.array([[0,1],[0,3]]),'time_stamps':np.array([1.,2.])}
    monkeypatch.setattr(report_bga,'load_streams',lambda p:({'spike_counts':stream},[]))
    values,info=first_run_status(tmp_path)
    assert values[0]==3 and values[2]==0 and np.isnan(values[1])
    assert info['status']=='ok' and info['sources'][0]['frames']==2


def test_reference_style_uses_solid_shank_colors_and_preserves_typography():
    from matplotlib.colors import to_rgba
    from bci_data_analysis_gui.report_bga import bga_figure,SHANK_COLORS
    from bci_data_analysis_gui.core.style import finish_figure
    layout={'bga_position':np.tile([[1,1]],(1024,1)),
            'position':np.column_stack([np.arange(1024)%128,np.arange(1024)%8])}
    values=np.full(1024,np.nan);values[:4]=[0,1,2,3]
    fig=bga_figure(layout,values,'20261111','run-006-Grid-offline','ok')
    finish_figure(fig)
    points=fig.axes[0].collections[0];colors=points.get_facecolors()
    assert np.allclose(colors[0],to_rgba('#000000'))
    assert np.allclose(colors[1],to_rgba(SHANK_COLORS[1]))
    assert np.allclose(colors[2],to_rgba(SHANK_COLORS[2]))
    assert np.allclose(colors[3],to_rgba(SHANK_COLORS[3]))
    assert np.allclose(colors[4],to_rgba('#BFC4CA'))
    assert len(points.get_edgecolors())==0
    assert fig._suptitle.get_text()=='Tianshu 3.0 - BGA Package · run-006-Grid-offline'
    assert fig._suptitle.get_fontsize()==18
    assert fig.axes[0].xaxis.label.get_fontsize()==20
    assert fig.axes[0].texts[0].get_fontsize()==5.8
    assert [t.get_text() for t in fig.legends[0].get_texts()][-2:]==['All codes = 0 (1)','Not transmitted (1020)']
