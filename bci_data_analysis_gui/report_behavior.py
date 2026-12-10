"""Per-run CSV behavior (trials, blocks, 60 s rolling BPS) shared by the comparison and day settings."""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
from .core import behavior
from .core.archive_logs import archived_logs
from .sections.s13_online_behavior_v1 import rolling_bps

def bundle_files(folder,mode):
    folder=Path(folder);trials=folder/'behavior/trials.csv'
    if not trials.is_file():trials=folder/'trials.csv'
    if not trials.is_file():return {}
    files={'trials':trials}
    if mode=='centerout' and trials.with_name('block_metrics.csv').is_file():files['blocks']=trials.with_name('block_metrics.csv')
    logs=archived_logs(folder/'logs','grid-task*.log')
    if not logs:logs=(archived_logs(folder/'logs','task.log') or archived_logs(folder/'logs','cursor_tasks_app.log'))[:1]
    files.update({f'log_{i}':p for i,p in enumerate(logs)})
    return files

def folder_info(folder):
    folder=Path(folder);meta={}
    for file in ('session_info.json','session.json'):
        p=folder/file
        if p.exists():meta.update(json.loads(p.read_text(encoding='utf-8-sig')))
    mode=meta.get('task_mode') or ('grid' if meta.get('task')=='Grid' or 'Grid' in folder.name else 'centerout')
    date=next((p.name for p in folder.parents if len(p.name)==8 and p.name.isdigit()),'')
    return mode,date,meta

def _compute_run_behavior(files,mode,label,date,folder):
    trials=behavior._from_csv(files,mode)
    if mode=='grid' and 'task_config' in files:
        cfg=json.loads(files['task_config'].read_text(encoding='utf-8-sig'));g=cfg.get('GRID_TASK',{});n=int(g.get('GRID_ROWS',0))*int(g.get('GRID_COLS',0))
        if n>1:
            for r in trials:
                if np.isfinite(r['bits']) and not np.isclose(r['bits'],np.log2(n)):raise ValueError(f'Grid dimensions disagree: {folder}')
                r['bits']=float(np.log2(n))
    block=defaultdict(list)
    for r in trials:block[r['block']].append(r)
    blocks=[dict(block=b,**{k:v for k,v in behavior.metrics(t,mode).items() if k!='bps'}) for b,t in sorted(block.items())]
    metric=behavior.metrics(trials,mode);win=rolling_bps.windows(trials,mode,session=label,date=date,run=str(folder));daily=rolling_bps.daily_summary(win,mode,dates=[date])[0]
    return dict(trials=trials,blocks=blocks,metric=metric,windows=win,daily=daily)


def behavior_run_inputs(files,mode,label):
    from .report_run_pool import file_inputs,dependencies
    from .sections.s13_online_behavior_v1 import co8_bps
    return dict(sources=file_inputs(files),mode=mode,label=label,sampling=rolling_bps.sampling_mode(),
        code=dependencies(_compute_run_behavior,behavior.__file__,rolling_bps.__file__,co8_bps.__file__))
