from collections import defaultdict

import numpy as np
import pytest

from bci_data_analysis_gui import storage
from bci_data_analysis_gui.core.filters import TrialFilter
from bci_data_analysis_gui.core.synthetic import make_session
from bci_data_analysis_gui.report_dsnr import render_dsnr
from bci_data_analysis_gui.report_layout import DSNR_CATEGORY
from bci_data_analysis_gui.reporting import report_plan
from bci_data_analysis_gui.runner import build_context, run_section
from bci_data_analysis_gui.sections import versions
from bci_data_analysis_gui.sections.s16_dsnr_v1.section import calculate, decode, score
from bci_data_analysis_gui.sections.x11_dsnr_v1.section import by_run, lowess


def test_gain_and_robust_noise():
    u = np.array([[1,0],[-1,0],[0,1],[0,-1]], float)
    y = u*2 + [1., .5]
    metrics = score(u, y)
    assert metrics['gain'] == pytest.approx(2)
    assert metrics['dsnr'] == pytest.approx(2/(.75*1.4826))
    with pytest.raises(ValueError):
        score(u, u)


def test_no_block_leakage_in_decoder_or_calibration():
    rng = np.random.default_rng(42)
    features, errors, trials = [], [], []
    for block in range(5):
        for angle in np.arange(8)*np.pi/4:
            target = np.tile([np.cos(angle), np.sin(angle)], (15, 1))
            features.append(target+rng.normal(0,.4,target.shape))
            errors.append(target)
            trials.append(dict(block=block))
    decode(trials, features, errors)
    original = [t['decoded_x'] for t in trials[:8]]
    for i in range(8):
        errors[i] = errors[i][:, ::-1]*3
    decode(trials, features, errors)
    np.testing.assert_allclose(original, [t['decoded_x'] for t in trials[:8]])


def test_lowess_duplicate_dates_gaps_and_missing_scores():
    assert not lowess([1,1,2], [2,3,4])
    days = np.array([1, 1, 3, 7, 8])
    line = lowess(days, days*.25+1)
    np.testing.assert_allclose([r['dsnr_lowess'] for r in line], np.arange(1,9)*.25+1)
    row = dict(date='2026-12-01', run='run-001', run_group='g', task='grid', online=False,
               trials=60, tuned_channels=None, signal_channels=120, reason='')
    runs = by_run([dict(row, dsnr=1), dict(row, dsnr=3), dict(row, dsnr=None, run_group='h')])
    assert len(runs) == 2 and runs[0]['dsnr'] == 2 and runs[0]['tuned_channels'] is None
    assert runs[1]['dsnr'] is None


def test_s16_x11_and_report_agree(tmp_path):
    session = make_session(n_blocks=10)
    criteria = TrialFilter()
    section = versions('s16')[-1]
    info, trials = calculate(session, criteria, section.defaults())
    assert info['dsnr'] is not None
    assert info['signal_channels'] == np.any(session.counts > 0, axis=0).sum()
    folds = defaultdict(set)
    for t in trials:
        folds[t['block']].add(t['fold'])
    assert all(len(f) == 1 for f in folds.values())
    excluded, _ = calculate(session, criteria, dict(section.defaults(), min_trials=1000))
    assert excluded['dsnr'] is None and excluded['reason']
    cross = versions('x11')[-1]
    result = run_section(cross, build_context([session], criteria, {}, cross))
    assert result.tables['dsnr_runs'][0]['dsnr'] == pytest.approx(info['dsnr'])
    s05 = versions('s05')[-1]
    stats = run_section(s05, build_context([session], criteria, {}, s05)).summary
    assert result.tables['dsnr_runs'][0]['tuned_channels'] == stats['significant_channels']
    for _, fig in result.figures:
        fig.clear()
    jobs, report = report_plan([session.recording], lambda s: s.defaults(), include_run_exports=True)
    assert any(s.id == 's16' for s, _, _ in jobs)
    storage.write_csv(tmp_path/'t.csv', trials)
    entries = [dict(folder=str(tmp_path), job=dict(section=sid, recordings=[str(session.recording.path)]),
                    record=dict(summary=summary, tables=dict(dsnr_trials='t.csv')))
               for sid, summary in [('s16',info), ('s05',stats)]]
    meta = render_dsnr(tmp_path, entries, report, 100)
    assert meta['scored'] == 1
    folder = tmp_path/DSNR_CATEGORY
    assert len(list(folder.glob('*.png'))) == 7 and len(list(folder.glob('*.pdf'))) == 7
    assert len(list((folder/'runs').glob('*.csv'))) == 1
    exported = storage.read_table(folder/'dsnr_runs.csv')[0]
    assert float(exported['dsnr']) == pytest.approx(info['dsnr'])
    assert int(exported['tuned_channels']) == stats['significant_channels']


def test_paper_daily_mean_then_lowess_and_mode_split(tmp_path):
    from statsmodels.nonparametric.smoothers_lowess import lowess as reference
    from bci_data_analysis_gui.report_dsnr_daily import export_daily_trends, daily_means
    from datetime import date

    (tmp_path/'task_config.json').write_text('{"CONTROL":{"BCI_ASSIST_ONLY":true}}')
    rows = [dict(date=f'2026-11-{i:02d}', online=False, dsnr=float(i%4), run_group='legacy')
            for i in range(1, 24)]
    rows += [dict(rows[0], online=True, dsnr=5.), dict(rows[0], dsnr=None),
             dict(rows[0], online=True, dsnr=9., run_group=str(tmp_path))]
    assert daily_means([]) == []
    assert daily_means(rows[:2])[1]['dsnr_lowess'] == 2.
    def check_plot(fig, target):
        ax = fig.axes[0]
        assert ax.get_xlabel() == 'Days since implantation'
        assert ax.lines[0].get_xdata()[0] == 46
        fig.clear()

    meta = export_daily_trends(tmp_path, rows, check_plot, date(2026, 9, 16))
    assert meta['implant_date'] == '2026-09-16'
    assert meta['assist_only'] == [str(tmp_path)]
    all_rows = storage.read_table(tmp_path/'05_daily_LOWESS_all.csv')
    offline = storage.read_table(tmp_path/'06_daily_LOWESS_offline.csv')
    bci = storage.read_table(tmp_path/'07_daily_LOWESS_BCI.csv')
    assert int(all_rows[0]['days_since_implant']) == 46
    assert len(all_rows) == 23 and int(all_rows[0]['n_runs']) == 3
    assert float(all_rows[0]['dsnr_mean']) == 5.
    assert float(offline[0]['dsnr_mean']) == 1.
    assert len(bci) == 1 and float(bci[0]['dsnr_mean']) == 5.
    x = np.arange(23) + date(2026, 11, 1).toordinal()
    expected = reference([5.] + [i%4 for i in range(2,24)], x, frac=.3)
    np.testing.assert_allclose([float(r['dsnr_lowess']) for r in all_rows], expected[:,1])


@pytest.mark.parametrize('name,day', [('hanhuo', '2026-09-09'), ('keaiduo', '2026-09-16'),
                                      ('pingtou', '2026-11-13'), ('平头', '2026-11-13')])
def test_implant_day_zero(tmp_path, name, day):
    from bci_data_analysis_gui import config
    from bci_data_analysis_gui.report_dsnr_daily import _day

    subject = config.subject_id([tmp_path/name/'recording.xdf'])
    assert _day({'date': day}, config.IMPLANT_DATES[subject]) == 0
