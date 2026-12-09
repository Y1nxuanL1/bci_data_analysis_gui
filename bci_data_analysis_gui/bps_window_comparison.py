"""Experimental wall-clock BPS. Production active-time defaults remain unchanged."""
from datetime import datetime
import math
import numpy as np
from .core import behavior
from .sections.s13_online_behavior_v1 import co8_bps

METHODS = [
    dict(id='M1',label='现有：60 s 有效时间 / 1 s 有效时间步长',clock='active',window=60),
    dict(id='M2',label='60 s 自然时间 / 1 s 自然时间步长',clock='wall',window=60),
    dict(id='M3',label='30 s 有效时间 / 1 s 有效时间步长',clock='active',window=30),
]
WALL_METHOD = ('Wall-clock windows from first attempt start through the last trial_end_iso (including final feedback), '
    'including inter-trial gaps, feedback, and block breaks; initial setup and time after final recorded trial are excluded. '
    '60 s trailing windows, step 1 s; long runs start at 60 s, no fractional terminal step. '
    'Only an entirely valid run shorter than 60 s uses its complete observed span. '
    'Successful outcomes count at acquisition_iso; failed attempts count at trial_start_iso + verified active duration. '
    'Missing timestamps, unknown outcomes, overlapping active attempts, or trial-ID gaps split segments; windows never bridge them. '
    'Grid BPS=successes*log2(N)/wall seconds; CO8 Neuralink/Wolpaw use wall seconds. '
    'Fitts keeps its conventional successful-movement-time denominator, with fully contained attempts selected by wall-clock window.')

def _time(text):
    try:return datetime.fromisoformat(text)
    except (ValueError,TypeError):return None

def wall_windows(trials, raw, mode, *, session='', date='', run=''):
    """Use explicit civil timestamps; never infer idle periods from concatenated durations."""
    raw_by_id={int(r['trial_num_overall']):r for r in raw}
    known={'acquired','timeout','miss','incorrect','wrong_target'}
    segments=[];segment=[];previous=None;notes=[];anchor=None
    for row in sorted(trials,key=lambda t:t['trial']):
        r=raw_by_id.get(row['trial'],{});start=_time(r.get('trial_start_iso'));end=_time(r.get('acquisition_iso')) if row['outcome']=='acquired' else None
        duration=row.get('duration_s',math.nan)
        if start is not None and anchor is None:anchor=start
        valid=start is not None and row['outcome'] in known and math.isfinite(duration) and duration>0
        if valid:
            a=(start-anchor).total_seconds()
            b=(end-anchor).total_seconds() if end is not None else a+duration
            tail=_time(r.get('trial_end_iso'))
            tail=(tail-anchor).total_seconds() if tail is not None else math.nan
            valid=math.isfinite(tail) and tail>=b-1e-5 and b>a and (row['outcome']!='acquired' or end is not None)
        if not valid:
            if segment:segments.append(segment)
            segment=[];previous=None;notes.append(dict(trial=row['trial'],reason='missing/invalid outcome or timestamps'));continue
        if previous is not None and (row['trial']!=previous['trial']+1 or a<segment[-1][2]-1e-5):
            segments.append(segment);segment=[]
            notes.append(dict(trial=row['trial'],reason='trial-ID gap or overlapping active intervals'))
        segment.append((dict(row),a,b,tail));previous=row
    if segment:segments.append(segment)
    complete=len(segments)==1 and len(segments[0])==len(trials)
    result=[]
    for sid,segment in enumerate(segments):
        origin,stop=segment[0][1],segment[-1][3];length=stop-origin
        if length<=0:continue
        if length<60-1e-9:
            if not complete:continue
            ends=[length]
        else:ends=np.arange(60,length+1e-9,1)
        bitset={r['bits'] for r,_,_,_ in segment}
        bit=next(iter(bitset)) if len(bitset)==1 and all(math.isfinite(v) for v in bitset) else math.nan
        for offset in ends:
            right=origin+offset;left=max(origin,right-60);seconds=right-left
            overlap=[(r,a,b,t) for r,a,b,t in segment if a<right-1e-9 and b>left+1e-9]
            done=[dict(r,duration_s=b-max(a,left)) for r,a,b,t in overlap if b<=right+1e-9]
            fully=[r for r,a,b,t in overlap if a>=left-1e-9 and b<=right+1e-9]
            values=behavior.metrics(done,mode)
            sel=co8_bps.grid_metrics(done) if mode=='grid' else co8_bps.co8_metrics(done,behavior.metrics(fully,mode)['bps'])
            active=sel['active_attempt_seconds']
            for key in ('neuralink_bps','wolpaw_bps'):sel[key]=sel[key]*active/seconds if done else 0.
            # Unlike M1/M3, the denominator is elapsed wall time, not active coverage.
            sel['active_attempt_seconds']=sum(max(0,min(b,right)-max(a,left)) for r,a,b,t in overlap)
            values.update(sel)
            values['bps']=sum(r['outcome']=='acquired' for r in done)*bit/seconds if mode=='grid' else sel['fitts_bps']
            if mode=='grid':values['grid_cells']=round(2**bit) if math.isfinite(bit) else None
            touching=overlap or [(r,a,b,t) for r,a,b,t in segment if a<=right and t>=left]
            result.append(dict(session=session,date=date,run_key=run or session,segment_id=sid,
                trial_start=touching[0][0]['trial'] if touching else None,trial_end=touching[-1][0]['trial'] if touching else None,
                window_start_wall_s=left,window_end_wall_s=right,window_start_active_s=math.nan,window_end_active_s=math.nan,
                window_seconds=60,step_seconds=1,effective_window_seconds=seconds,window_ratio=seconds/60,
                window_trials=len(done),window_attempts=len(overlap),partial_window=seconds<60-1e-9,
                fitts_fully_contained_trials=len(fully),**values))
    return result,dict(clock='wall',observed_segments=len(segments),complete_timing=complete,notes=notes,
        observed_span_seconds=(segments[-1][-1][3]-segments[0][0][1]) if complete else None,
        segment_spans=[dict(start=s[0][1],end=s[-1][3],trials=len(s)) for s in segments])
