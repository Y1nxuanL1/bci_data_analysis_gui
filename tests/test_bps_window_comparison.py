from datetime import datetime,timedelta
import pytest
from bci_data_analysis_gui.bps_window_comparison import wall_windows
from bci_data_analysis_gui.sections.s13_online_behavior_v1 import rolling_bps

def data(starts,durations,feedback=0):
    origin=datetime(2026,11,24,10)
    trials=[];raw=[]
    for i,(start,duration) in enumerate(zip(starts,durations),1):
        trials.append(dict(trial=i,block=1,outcome='acquired',duration_s=duration,rt_s=duration,outbound_s=duration,bits=3))
        raw.append(dict(trial_num_overall=str(i),trial_start_iso=(origin+timedelta(seconds=start)).isoformat(),
            acquisition_iso=(origin+timedelta(seconds=start+duration)).isoformat(),
            trial_end_iso=(origin+timedelta(seconds=start+duration+feedback)).isoformat()))
    return trials,raw

def test_wall_includes_gaps_and_final_feedback_and_uses_natural_step():
    trials,raw=data([0,20,40,60],[10]*4,feedback=2)
    windows,info=wall_windows(trials,raw,'grid')
    assert [w['window_end_wall_s'] for w in windows]==list(range(60,73))
    assert windows[0]['bps']==pytest.approx(9/60)
    assert windows[-1]['bps']==pytest.approx(9/60)
    assert info['observed_span_seconds']==72
    assert rolling_bps.windows(trials,'grid')[0]['bps']==pytest.approx(12/40)

def test_30_active_second_variant_and_defaults_unchanged():
    trials,_=data(list(range(0,70,10)),[10]*7)
    default=rolling_bps.windows(trials,'grid')
    explicit=rolling_bps.windows(trials,'grid',window_seconds=60,step_seconds=1)
    assert default==explicit
    short=rolling_bps.windows(trials,'grid',window_seconds=30)
    assert len(default)==11 and len(short)==41
    assert short[0]['bps']==pytest.approx(9/30)
    assert short[0]['window_seconds']==30 and short[0]['window_ratio']==1

def test_wall_short_run_uses_whole_wall_span_not_active_span():
    trials,raw=data([0,20],[10,10],feedback=2)
    result,info=wall_windows(trials,raw,'grid')
    assert len(result)==1 and result[0]['bps']==pytest.approx(6/32)
    assert result[0]['effective_window_seconds']==32

def test_missing_timing_splits_and_never_creates_partial_fragments():
    trials,raw=data([0,20,40],[10]*3)
    raw[1]['trial_start_iso']=''
    result,info=wall_windows(trials,raw,'grid')
    assert result==[] and not info['complete_timing']
    assert info['notes'][0]['trial']==2

def test_outcome_at_left_cutoff_excluded_and_future_success_never_counts():
    trials,raw=data([0,20,40,60],[20]*4)
    rows,_=wall_windows(trials,raw,'grid')
    assert all(r['bps']==pytest.approx(9/60) for r in rows)
    assert rows[-1]['window_start_wall_s']==20

def test_co8_timeout_consumes_wall_time_and_fitts_keeps_movement_denominator():
    trials,raw=data([0,20,40],[10]*3)
    trials[1]['outcome']='timeout';raw[1]['acquisition_iso']=''
    rows,_=wall_windows(trials,raw,'centerout')
    assert len(rows)==1 and rows[0]['timeouts']==1
    assert rows[0]['neuralink_bps']==pytest.approx(2*__import__('math').log2(7)/50)
    assert rows[0]['fitts_bps']==pytest.approx(6/20)

def test_acquire_sampling_uses_exact_event_endpoints_and_counts_failure_time():
    trials,_=data([0,20,40,60],[20]*4)
    trials[1]['outcome']='timeout'
    rows=rolling_bps.windows(trials,'grid',sampling='acquire')
    assert [r['window_end_active_s'] for r in rows]==[60,80]
    assert [r['trigger_trial'] for r in rows]==[3,4]
    assert all(r['bps']==pytest.approx(6/60) for r in rows)
    assert all(r['step_seconds'] is None for r in rows)
    trials,_=data([0,20,40],[20,20,20.3])
    rows=rolling_bps.windows(trials,'grid',sampling='acquire')
    assert len(rows)==1 and rows[0]['window_end_active_s']==pytest.approx(60.3)
    assert rows[0]['trigger_trial']==3

def test_acquire_short_run_emits_each_success_with_actual_elapsed_time():
    trials,_=data([0,10,20],[10]*3)
    trials[1]['outcome']='timeout'
    rows=rolling_bps.windows(trials,'grid',sampling='acquire')
    assert [r['window_end_active_s'] for r in rows]==[10,30]
    assert [r['bps'] for r in rows]==pytest.approx([3/10,6/30])
    assert all(r['partial_window'] for r in rows)

def test_acquire_long_run_does_not_emit_early_partial_windows_or_failure_endpoints():
    trials,_=data([0,10,20],[10,10,50]);trials[-1]['outcome']='timeout'
    assert rolling_bps.windows(trials,'grid',sampling='acquire')==[]
