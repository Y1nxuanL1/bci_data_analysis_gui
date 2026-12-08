"""CSV-backed control-mode comparison, joined to saved configurations by run identity."""
from collections import defaultdict
from pathlib import Path
import csv, json, math, os, re, shutil, subprocess, tempfile
from . import storage
from .core.run_config import configured_run_name, naming_config
from .report_behavior import folder_info, bundle_files, behavior_run_inputs, _compute_run_behavior
from .sections.s13_online_behavior_v1 import rolling_bps
from .sections.base import new_figure

CATEGORY = '11_脑控与离线摇杆_BPS_TTT'
WORKBOOK_NAME = 'behavior_config_stat.xlsx'
COLORS = {'BCI': '#0072B2', 'Joystick': '#D55E00', 'Unknown': '#999999'}
REPORT_VARIANTS = (
    ('Dwell_0p01s', '0.01 s dwell', True, False),
    ('BCI_Assist_Off', '排除辅助脑控', False, True),
    ('Dwell_0p01s_BCI_Assist_Off', '0.01 s dwell · 排除辅助脑控', True, True),
)

def flatten(value, prefix=''):
    result = {}
    for key, item in value.items():
        name = f'{prefix}.{key}' if prefix else key
        if isinstance(item, dict): result.update(flatten(item, name))
        else: result[name] = item
    return result

def discover(paths, excluded=('20261116',)):
    """Include CSV-only days between selected dates; only canonical numbered runs."""
    days = set()
    for value in paths:
        p = Path(value)
        days.update(x for x in (p, *p.parents) if re.fullmatch(r'20\d{6}', x.name))
    result = []
    for root in {d.parent for d in days}:
        selected = sorted(d.name for d in days if d.parent == root)
        for day in sorted(root.iterdir()):
            if day.is_dir() and selected[0] <= day.name <= selected[-1] and re.fullmatch(r'20\d{6}', day.name) and day.name not in excluded:
                result.extend(p for p in day.glob('run-*') if p.is_dir() and re.match(r'run-\d+-',p.name))
    return sorted(set(result))

def config_path(folder):
    return next((p for p in (folder/'task_config.json',folder/'config/task_config.json') if p.is_file()), None)

def source_signature(paths):
    from .report_run_pool import file_inputs
    files = {}
    for folder in discover(paths):
        mode, _, _ = folder_info(folder)
        for key, path in bundle_files(folder,mode).items(): files[f'{folder}/{key}'] = path
        for p in (config_path(folder), folder/'session.json', folder/'session_info.json'):
            if p and p.is_file(): files[str(p)] = p
        files[str(folder)] = folder/'task_config.json' if (folder/'task_config.json').exists() else folder/'session_info.json'
    # Folder inventory also invalidates a previously missing-config/CSV result.
    return dict(folders=[str(p) for p in discover(paths)], files=file_inputs({k:p for k,p in files.items() if p.is_file()}))

def _xdf_behavior_data(paths, mode, label, day, folder):
    from .core import behavior
    from .core.catalog import describe
    from .core.session import Session

    trials, windows = [], []
    for path in paths:
        recording = describe(path, folder)
        raw, _, _ = behavior.collect(Session.load(recording))
        trials.extend(raw)
        windows.extend(rolling_bps.windows(raw, mode, session=label, date=day, run=str(folder)))
    return dict(trials=trials, windows=windows, metric=behavior.metrics(trials, mode))


def collect(folders, pool, progress=lambda s: None, *, include_samples=False, recordings_by_folder=None):
    rows, full, sources = [], [], []
    samples = {}
    recordings_by_folder = recordings_by_folder or {}
    for folder in folders:
        folder = Path(folder); mode, day, meta = folder_info(folder)
        p = config_path(folder); cfg = json.loads(p.read_text(encoding='utf-8-sig')) if p else {}
        fields = flatten(cfg); ctl=cfg.get('CONTROL',{}); g=cfg.get('GRID_TASK',{}); timing=cfg.get('GENERAL_TIMING',{})
        task=meta.get('task') or ('Grid' if mode=='grid' else 'CO8')
        run=re.match(r'run-(\d+(?:-[a-z])?)-',folder.name)[1]
        date=f'{day[:4]}-{day[4:6]}-{day[6:]}'
        start=meta.get('basic_information',{}).get('start_time') or meta.get('started_at','')
        control = 'BCI' if ctl.get('BCI_ENABLED') else 'Joystick' if ctl.get('JOYSTICK_ENABLED') else 'Unknown'
        recordings = recordings_by_folder.get(folder.resolve(), ())
        if control == 'Unknown' and recordings and ctl.get('JOYSTICK_ENABLED') is not False:
            control = 'BCI' if recordings[0].get('online') else 'Joystick'
        if control == 'Unknown' and include_samples and ctl.get('JOYSTICK_ENABLED') is not False:
            from .core.catalog import RUN_PREFIX

            if match := RUN_PREFIX.match(folder.name):
                control = 'BCI' if match['mode'].lower() == 'online' else 'Joystick'
        decoder=cfg.get('REALTIME_DECODER',{}); model=decoder.get('ACTIVE_MODEL',''); update=decoder.get('ONLINE_UPDATE',{}); u=update.get('MODELS',{}).get(model.upper(),{})
        row=dict(config_key=f'{date}|{task}|{run}',date=date,task=task,run=run,control=control,mode=mode,start=start,status='missing_trials',
            grid=f'{g["GRID_ROWS"]}x{g["GRID_COLS"]}' if mode=='grid' and g.get('GRID_ROWS') and g.get('GRID_COLS') else None,dwell_s=timing.get('DWELL_TIME_SEC'),timeout_s=timing.get('TRIAL_TIMEOUT_SEC'),
            preview_next_target=g.get('PREVIEW_NEXT_TARGET') if mode=='grid' else 'n.a.',nearby_assist=g.get('NEARBY_TARGET_ASSIST_ENABLED') if mode=='grid' else 'n.a.',
            blocks=(g if mode=='grid' else cfg.get('CENTER_OUT_TASK',{})).get('NUM_BLOCKS'),joystick_gain=ctl.get('POS_SCALE_FACTOR'),
            bci_velocity_scale=ctl.get('BCI_VELOCITY_SCALE'),bci_smooth_alpha=ctl.get('BCI_VELOCITY_SMOOTH_ALPHA'),bci_cursor_mode=ctl.get('BCI_CURSOR_MODE'),
            configured_model=model,online_update=update.get('ENABLED'),active_model_update=u.get('ENABLED'),blocks_per_update=u.get('BLOCKS_PER_UPDATE'),
            min_blocks_for_refit=u.get('MIN_BLOCKS_FOR_REFIT'),blend_alpha=u.get('BLEND_ALPHA'),auto_swap=u.get('AUTO_SWAP'),
            config_source=str(p) if p else 'missing config',run_folder=str(folder))
        fields_for_name = naming_config(cfg)
        row.update(nearby_radius=fields_for_name['nearby_radius'],
                   nearby_probability=fields_for_name['nearby_probability'],
                   bci_target_assist_enabled=fields_for_name['bci_target_assist_enabled'],
                   bci_target_assist_speed=fields_for_name['bci_target_assist_speed'])
        number, _, part = run.partition('-')
        row['run_name'] = (configured_run_name(folder, number, task, 'online' if control == 'BCI' else 'offline',
                                               part=part or None)
                           if cfg and control != 'Unknown' else folder.name)
        files=bundle_files(folder,mode)
        if files or recordings:
            if mode=='grid' and (folder/'task_config.json').is_file(): files['task_config']=folder/'task_config.json'
            label=f'{day[4:6]}-{day[6:]} {folder.name}'
            try:
                if 'trials' in files:
                    inputs=behavior_run_inputs(files,mode,label)
                    data,cached,hit=pool.get('BPS_TTT_data',str(folder),inputs,lambda out:_compute_run_behavior(files,mode,label,day,folder))
                    sources.append(dict(config_key=row['config_key'],pool=str(cached),cache_hit=hit,inputs=inputs))
                else:
                    paths = [Path(rec['path']) for rec in recordings]
                    data = _xdf_behavior_data(paths, mode, label, day, folder)
                    sources.append(dict(config_key=row['config_key'], recordings=list(map(str, paths))))
                stat,=rolling_bps.run_summary(data['windows'],mode,runs=[dict(run_key=str(folder),date=day,session=label)],trials_by_run={str(folder):data['trials']})
                row.update({k:v for k,v in stat.items() if k not in ('date','run','run_key')})
                row.update(status='ok' if data['trials'] else 'empty_trials',trials=len(data['trials']),successes=sum(t['outcome']=='acquired' for t in data['trials']),windows=len(data['windows']))
                row['attempts']=data['metric']['attempts']
                row['success_rate']=data['metric']['success_pct']/100
                if include_samples:
                    bps_key = 'neuralink_bps' if mode == 'centerout' else 'bps'
                    samples[row['config_key']] = {
                        'bps': [w[bps_key] for w in data['windows'] if math.isfinite(w[bps_key])],
                        'ttt': [t['rt_s'] for t in data['trials']
                                if t['outcome'] == 'acquired' and math.isfinite(t['rt_s'])],
                    }
            except (ValueError,KeyError) as exc:
                row.update(status='invalid_behavior',error=str(exc))
        rows.append(row);full.append(dict(config_key=row['config_key'],fields=fields,source=row['config_source']))
        progress(f'{date} {task} run{run}: {row["status"]}')
    rows.sort(key=lambda r:(r['date'],r['start'],r['run_folder']))
    for i,r in enumerate(rows,2):r['excel_row']=i;r['plot_id']=f'{i-1:02d}'
    full.sort(key=lambda r:next(i for i,x in enumerate(rows) if x['config_key']==r['config_key']))
    changes=[]; previous=None
    for r in full:
        if previous and previous['fields'] and r['fields']:
            for key in sorted(set(previous['fields'])|set(r['fields'])):
                a=previous['fields'].get(key,'未保存字段');b=r['fields'].get(key,'未保存字段')
                if a!=b and not key.startswith('SESSION.'):
                    changes.append(dict(config_key=r['config_key'],previous=previous['config_key'],field=key,before=a,after=b,
                                        kind='新增' if key not in previous['fields'] else
                                        '缺失' if key not in r['fields'] else '值变化'))
        if r['fields']:
            previous=r
    payload = dict(rows=rows,full_config=full,changes=changes,sources=sources,method=rolling_bps.method())
    if include_samples:
        payload['samples'] = samples
    return payload

def _box(ax, x, values, color, width, *, show_peak=False):
    if not values:
        return
    ax.boxplot(values, positions=[x], widths=width, manage_ticks=False, patch_artist=True,
               whis=1.5, showfliers=False,
               boxprops=dict(facecolor=color, edgecolor=color, alpha=.55),
               medianprops=dict(color='#18232b', linewidth=1.25),
               whiskerprops=dict(color=color), capprops=dict(color=color))
    if show_peak:
        peak = max(values)
        ax.scatter(x, peak, color=color, marker='*', s=60, zorder=5)
        ax.annotate(f'{peak:.3g}', (x, peak), (0, 7), textcoords='offset points',
                    ha='center', va='bottom', color=color, fontsize=8)


def _box_legend(series, peak_label):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=COLORS[control], edgecolor=COLORS[control], alpha=.55, label=label)
               for control, label in series]
    return [*handles, Line2D([], [], color='#555555', marker='*', ls='', label=peak_label)]


def figure(rows,mode,title,*,label_all_points=False,show_notes=True,samples=None):
    from .core import run_axis
    mixed = mode is None
    if mixed and samples is None:
        rows = [dict(row, **{f'combined_bps_{stat}': row.get(f'{prefix}_{stat}')
                            for stat in ('median', 'q1', 'q3', 'peak')})
                for row in rows
                for prefix in ('neuralink_bps' if row['mode'] == 'centerout' else 'bps',)]
    methods = [('combined_bps', 'BPS')] if mixed else rolling_bps.methods(mode)
    specs=[(k+'_median',k+'_q1',k+'_q3',label+' (bits/s)',k+'_peak') for k,label in methods]
    specs.append(('rt_median_s','rt_q1_s','rt_q3_s','TTT (s; includes dwell)',None))
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    labels = [f"{r['date'][5:]} {r.get('run_name', r['run'])} #{r['plot_id']}" for r in rows]
    measure = TextToPath()
    tick_depth = max((measure.get_text_width_height_descent(label, FontProperties(size=11), False)[0]
                      for label in labels), default=0) / 72
    table_rows = [dict(date=r['date'], run=r['run'], run_key=r['run_folder'],
                       task='CO8' if r['mode']=='centerout' else 'Grid',
                       online={'BCI': True, 'Joystick': False}.get(r['control']))
                  for r in rows] if run_axis.enabled() else []
    columns = run_axis.run_columns(table_rows) if table_rows else None
    footer_height = .19 * len(columns[0]) + .48 if columns else tick_depth + .68
    if show_notes:
        footer_height += .77 if columns else .62
    plot_height = len(specs) * (2.5 if samples is not None else 2.9) + 1.4
    height = plot_height + footer_height
    fig = new_figure(max(12,len(rows)*.56),height)
    fig.set_layout_engine(None)
    axes = fig.subplots(len(specs),1,sharex=True)
    fig.subplots_adjust(bottom=footer_height/height,top=1-1.1/height,
                        hspace=.18 if samples is not None else .35)
    fig.suptitle(title,fontsize=18)
    from matplotlib.lines import Line2D
    if samples is not None:
        handles = _box_legend((('BCI', '脑控 BCI'), ('Joystick', '离线摇杆 Joystick')), 'BPS 窗口峰值')
    else:
        handles = [Line2D([],[],color=COLORS[c],marker=m,ls='',label=l) for c,m,l in [('BCI','o','脑控 BCI'),('Joystick','s','离线摇杆 Joystick')]]+[Line2D([],[],color='#777777',marker='*',ls='',label='BPS 窗口峰值')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
    for ax,(key,q1,q3,label,peak) in zip(axes,specs):
        for i,r in enumerate(rows):
            if samples is not None:
                values = samples.get(r['config_key'], {}).get('bps' if peak else 'ttt', [])
                _box(ax, i, values, COLORS[r['control']], .45, show_peak=bool(peak))
                if not values:
                    ax.text(i,.03,'n.a.',transform=ax.get_xaxis_transform(),rotation=90,ha='center',color='#777777',fontsize=9)
                continue
            v=r.get(key,math.nan);c=COLORS[r['control']]
            if isinstance(v,(int,float)) and math.isfinite(v):
                ax.errorbar(i,v,yerr=[[v-r[q1]],[r[q3]-v]],fmt='o' if r['control']=='BCI' else 's',color=c,capsize=3)
                if label_all_points:
                    last = i == len(rows) - 1
                    ax.annotate(f'{v:.3g}', (i, v), xytext=(0, -8) if last else (6, -5),
                                textcoords='offset points', ha='center' if last else 'left',
                                va='top', fontsize=8, color=c,
                                bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=.3))
                elif len(rows)<=15:ax.annotate(f'{v:.2f}',(i,v),xytext=(3,5),textcoords='offset points',fontsize=11,color=c)
            else:ax.text(i,.03,'n.a.',transform=ax.get_xaxis_transform(),rotation=90,ha='center',color='#777777',fontsize=9)
            p=r.get(peak,math.nan)
            if peak and isinstance(p,(int,float)) and math.isfinite(p):
                ax.scatter(i,p,marker='*',s=65,color=c,alpha=.7)
                if label_all_points:
                    ax.annotate(f'{p:.3g}', (i, p), xytext=(0, 7), textcoords='offset points',
                                ha='center', va='bottom', fontsize=8, color=c)
        if label_all_points or samples is not None:
            ax.margins(y=.18 if samples is not None else .14)
        ax.set_ylabel(label,fontsize=14);ax.tick_params(labelsize=11);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2)
        for i in range(1,len(rows)):
            if rows[i]['date']!=rows[i-1]['date']:ax.axvline(i-.5,color='#888888',ls='--',lw=.7)
    if table_rows:
        axes[-1].set_xlim(-.5, len(rows)-.5)
        run_axis.table_axis(axes[-1], range(len(rows)), table_rows, columns=columns)
    else:
        axes[-1].set_xticks(range(len(rows)),labels,rotation=90,ha='center',va='top')
        for tick,r in zip(axes[-1].get_xticklabels(),rows):tick.set_color(COLORS[r['control']])
        axes[-1].set_xlabel('日期 / 任务 / run；#编号对应 Excel 的图编号',fontsize=14)
    if show_notes:
        methods_note = 'BPS 采用各范式口径：Grid 用 C × log₂(N) / T，CO8 用 Neuralink-style。\n' if mixed else ''
        sample_label = '逐 trial 结束取样' if rolling_bps.sampling_step() is None else 'step 1 s'
        fig.text(.5,.015,methods_note+f'60 s 有效尝试时长窗口，{sample_label}。长 run 使用完整窗口，整 run 不足 60 s 按实际时长折算。\n中位数 ± IQR（非置信区间）。TTT 每个成功 trial 仅计一次。不同范式、dwell、辅助设置请分组比较。',ha='center',fontsize=11)
    return fig


DAILY_METHOD = ('Grouped by date, paradigm and control mode. Boxplots pool BPS windows from within each '
                'run and TTT from each successful trial. Whiskers use 1.5 × IQR; the BPS star marks the '
                'largest sampled window. Joystick is shown first.')


def daily_rows(rows, *, samples):
    groups = defaultdict(list)
    for row in rows:
        if row['status'] == 'ok' and row['control'] in ('BCI', 'Joystick'):
            groups[row['date'], row['mode'], row['control']].append(row)
    daily = []
    for (date, mode, control), runs in sorted(groups.items()):
        summary = dict(date=date, mode=mode, control=control, n_runs=len(runs))
        summary['samples'] = {
            metric: [value for run in runs for value in samples.get(run['config_key'], {}).get(metric, ())]
            for metric in ('bps', 'ttt')
        }
        daily.append(summary)
    return daily


def daily_figure(daily):
    from .core.run_axis import table_axis

    modes = sorted({row['mode'] for row in daily}, reverse=True)
    dates = {mode: sorted({row['date'] for row in daily if row['mode'] == mode}) for mode in modes}
    series = (('Joystick', '离线摇杆', -.2), ('BCI', '脑控', .2))
    width = sum(max(5.5, len(days) * 1.05) for days in dates.values()) + 1.5
    fig = new_figure(max(width, 10), 6.5)
    fig.set_layout_engine(None)
    axes = fig.subplots(2, len(modes), squeeze=False, sharex='col',
                        gridspec_kw=dict(width_ratios=[max(5, len(dates[mode])) for mode in modes]))
    fig.subplots_adjust(left=.13 if len(modes) == 1 else .08, right=.975,
                        top=.83, bottom=.16, wspace=.32, hspace=.15)
    fig.suptitle('按日 · 离线摇杆与脑控 BPS / TTT', y=.98)
    handles = _box_legend(((key, label) for key, label, _ in series), '当日最高 BPS')
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .925), ncol=3, frameon=False)
    lookup = {(row['date'], row['mode'], row['control']): row for row in daily}
    for column, mode in enumerate(modes):
        days = dates[mode]
        for (metric, ylabel), ax in zip((('bps', 'BPS (bits/s)'), ('ttt', 'TTT (s; includes dwell)')), axes[:, column]):
            for key, _, offset in series:
                color = COLORS[key]
                for i, date in enumerate(days):
                    row = lookup.get((date, mode, key), {})
                    _box(ax, i + offset, row.get('samples', {}).get(metric, []), color, .29,
                         show_peak=metric == 'bps')
            ax.set(ylabel=ylabel, xlim=(-.6, len(days)-.4))
            ax.margins(y=.18)
            ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
            ax.grid(axis='y', alpha=.2)
            ax.tick_params(axis='x', bottom=False, labelbottom=False)
        if len(modes) > 1:
            axes[0, column].set_title('CO8' if mode == 'centerout' else 'Grid')
        counts = [[str(lookup.get((date, mode, control), {}).get('n_runs', 0))
                   for control, _, _ in series] for date in days]
        table_axis(axes[1, column], range(len(days)), [{'date': date} for date in days],
                   columns=(['日期', *(f'{label} run 数' for _, label, _ in series)], counts))
    return fig

def export_workbook(payload,path,*,previews=True):
    """Use the desktop's bundled Artifact Tool; never install dependencies in this repo."""
    node=os.environ.get('AITBCI_ARTIFACT_NODE'); modules=os.environ.get('AITBCI_ARTIFACT_MODULES')
    if not node:
        candidates=sorted(Path('C:/Program Files/WindowsApps').glob('OpenAI.CodexPrimaryRuntime.*/dependencies/node/bin/node.exe'),reverse=True)
        if not candidates:
            found=subprocess.run(['powershell','-NoProfile','-Command',"Get-AppxPackage '*CodexPrimaryRuntime*' | Select-Object -ExpandProperty InstallLocation"],capture_output=True,text=True)
            candidates=[Path(p.strip())/'dependencies/node/bin/node.exe' for p in found.stdout.splitlines() if p.strip()]
            candidates=sorted((p for p in candidates if p.is_file()),reverse=True)
        if not candidates:raise RuntimeError('未找到 Codex bundled Node；设置 AITBCI_ARTIFACT_NODE / AITBCI_ARTIFACT_MODULES')
        node=str(candidates[0])
    modules=modules or str(Path(node).parent.parent/'node_modules')
    with tempfile.TemporaryDirectory(prefix='bci-config-excel-') as tmp:
        tmp=Path(tmp);shutil.copy2(Path(__file__).with_name('control_comparison_excel.mjs'),tmp/'build.mjs')
        subprocess.run(['cmd','/c','mklink','/J',str(tmp/'node_modules'),modules],check=True,capture_output=True)
        (tmp/'source.json').write_text(json.dumps(storage.jsonable(payload),ensure_ascii=False,allow_nan=False,default=str),encoding='utf-8')
        try:
            completed=subprocess.run([node,str(tmp/'build.mjs'),str(tmp/'source.json'),str(Path(path).resolve()),*(['--no-previews'] if not previews else [])],capture_output=True,text=True,timeout=240,encoding='utf-8',errors='replace')
            if completed.returncode:raise RuntimeError('Excel export failed: '+completed.stderr[-6000:])
        finally:
            # Remove the junction itself before TemporaryDirectory cleanup.
            os.rmdir(tmp/'node_modules')

def render_comparison(work,report,font_percent,send,pool):
    from .core.catalog import run_folder

    recordings_by_folder = defaultdict(list)
    recordings = report.get('recordings', report.get('selection', []))
    paths = [r['path'] for r in recordings]
    for r in recordings:
        if (folder := run_folder(Path(r['path']))) is not None:
            recordings_by_folder[folder.resolve()].append(r)
    behavior_folders=report.get('offline_behavior_folders',[])+report.get('online_behavior_folders',[])
    paths+=behavior_folders
    if report.get('run_filter') is not None:
        folders = sorted(set(recordings_by_folder) | {Path(folder).resolve() for folder in behavior_folders})
        folders = [folder for folder in folders if re.match(r'run-\d+-',folder.name)]
    else:
        excluded={'20261116',*(x.replace('-','') for x in report.get('analysis_excluded_dates',[]))}
        folders=discover(paths,tuple(excluded))
    payload=collect(folders,pool,lambda msg:send('message',message=msg),include_samples=True,
                    recordings_by_folder=recordings_by_folder)
    return export_comparison(payload,work,font_percent)


def export_comparison(payload,work,font_percent):
    out=Path(work)/CATEGORY/'summary_all_runs'
    if not payload['rows']:return dict(category=CATEGORY,run_count=0,valid_runs=0,pngs=[],note='No numbered run folders in selection')
    out.mkdir(parents=True,exist_ok=True)
    samples = payload['samples']
    clean=storage.jsonable({key: value for key, value in payload.items() if key != 'samples'})
    # jsonable leaves nonfinite floats unchanged: represent unavailable values as null.
    def finite(x):
        if isinstance(x,dict):return {k:finite(v) for k,v in x.items()}
        if isinstance(x,list):return [finite(v) for v in x]
        return None if isinstance(x,float) and not math.isfinite(x) else x
    clean=finite(clean)
    (out/'comparison_data.json').write_text(json.dumps(clean,ensure_ascii=False,indent=2),encoding='utf-8')
    keys=list(dict.fromkeys(k for r in clean['rows'] for k in r))
    with (out/'run_statistics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(clean['rows'])
    plots = export_summary_figures(payload['rows'], out, font_percent, samples=samples)
    day_plots = export_day_figures(payload['rows'], out.parent/'summary_by_day', font_percent, samples=samples)
    variants = export_report_variants(payload['rows'], work, font_percent, samples=samples)
    write_summary_index(out, plots, day_plots, variants=variants)
    export_workbook(clean,out/WORKBOOK_NAME,previews=False)
    return dict(category=CATEGORY,run_count=len(payload['rows']),valid_runs=sum(r['status']=='ok' for r in payload['rows']),
                pngs=[str(plot.relative_to(work)) for plot in [*plots, *day_plots]],
                by_day_pngs=[str(plot.relative_to(work)) for plot in day_plots],
                variants=variants,
                excel=str((out/WORKBOOK_NAME).relative_to(work)),method=rolling_bps.method(),
                daily_method=DAILY_METHOD)


def _save_summary_plot(fig, plot, font_percent):
    from .core.style import finish_figure

    finish_figure(fig, font_percent)
    fig.savefig(plot, dpi=220, bbox_inches='tight', facecolor='white')
    fig.clear()
    return plot


def export_summary_figures(rows, out, font_percent, *, samples, suffix='', title_suffix=''):
    all_runs = figure(rows, None, '全部 run · 脑控与离线摇杆 BPS / TTT'+title_suffix,
                      label_all_points=True, show_notes=False, samples=samples)
    plots = [_save_summary_plot(all_runs, out/f'all_runs_BCI_Joystick_BPS_TTT{suffix}.png', font_percent)]
    if daily := daily_rows(rows, samples=samples):
        fig = daily_figure(daily)
        fig.suptitle(fig._suptitle.get_text()+title_suffix, y=.98)
        plots.append(_save_summary_plot(fig, out/f'by_day_BCI_Joystick_BPS_TTT{suffix}.png', font_percent))
    return plots


def export_day_figures(rows, out, font_percent, *, samples, suffix='', title_suffix=''):
    days = defaultdict(list)
    for row in rows:
        days[row['date']].append(row)
    out.mkdir(parents=True, exist_ok=True)
    plots = []
    for date, runs in sorted(days.items()):
        fig = figure(runs, None, f'{date} · 脑控与离线摇杆 BPS / TTT{title_suffix}',
                     label_all_points=True, show_notes=False, samples=samples)
        plots.append(_save_summary_plot(fig, out/f'{date}_BCI_Joystick_BPS_TTT{suffix}.png', font_percent))
    return plots


def export_report_variants(rows, work, font_percent, *, samples):
    """Publish the same three behavioral views for each category with data."""
    from .report_behavior import CATEGORIES as OFFLINE
    from .reporting import CATEGORIES as REPORT_SECTIONS

    categories = (
        (REPORT_SECTIONS[4], 'centerout', 'BCI'), (REPORT_SECTIONS[5], 'grid', 'BCI'),
        (OFFLINE['grid'], 'grid', 'Joystick'), (OFFLINE['centerout'], 'centerout', 'Joystick'),
    )
    rows = [row for row in rows if row['status'] == 'ok' and samples.get(row['config_key'])
            and any(samples[row['config_key']].values())]
    variants = {}
    for key, label, dwell_only, assist_off in REPORT_VARIANTS:
        subset = [row for row in rows if (not dwell_only or row['dwell_s'] == .01)
                  and (not assist_off or row['control'] != 'BCI'
                       or row['bci_target_assist_enabled'] is not True)]
        if not subset:
            continue
        outputs = {}
        for category, mode, control in categories:
            runs = [row for row in subset if row['mode'] == mode and row['control'] == control]
            if not runs:
                continue
            out = work/category/'summary_all_runs'
            out.mkdir(parents=True, exist_ok=True)
            title = f'{category.split("_", 1)[1].replace("_", " ")} · BPS / TTT · {label}'
            fig = figure(runs, None, title, label_all_points=True, show_notes=False, samples=samples)
            path = _save_summary_plot(fig, out/f'Run_BPS_TTT_summary_{key}.png', font_percent)
            outputs[category] = [path.relative_to(work).as_posix()]
        out = work/CATEGORY/'summary_all_runs'
        suffix, title_suffix = f'_{key}', f' · {label}'
        plots = export_summary_figures(subset, out, font_percent, samples=samples,
                                       suffix=suffix, title_suffix=title_suffix)
        plots.extend(export_day_figures(subset, out.parent/'summary_by_day', font_percent,
                                        samples=samples, suffix=suffix, title_suffix=title_suffix))
        outputs[CATEGORY] = [path.relative_to(work).as_posix() for path in plots]
        variants[key] = dict(label=label, pngs=outputs)
    return variants


def write_summary_index(out, plots, day_plots, *, variants=None):
    summary_links = ''.join(f'<p><a href="{plot.name}">{label}</a></p>'
                            for plot, label in zip(plots, ('全部 run 汇总图', '按日聚合对比图')))
    daily_links = ''.join(f'<li><a href="../summary_by_day/{plot.name}">{plot.name[:10]}</a></li>'
                          for plot in day_plots)
    variant_links = ''.join(
        f'<li><a href="{Path(paths[0]).name}">{variant["label"]} · 全部 run</a> · '
        f'<a href="{Path(paths[1]).name}">按日聚合</a></li>'
        for variant in (variants or {}).values() if len(paths := variant['pngs'][CATEGORY]) >= 2
    )
    (out/'index.html').write_text(
        '<meta charset="utf-8"><h1>脑控与离线摇杆 BPS / TTT</h1>'
        f'<p><a href="{WORKBOOK_NAME}">下载配置与统计 Excel</a></p>'
        f'{summary_links}<h2>每日逐 run 图</h2><ul>{daily_links}</ul>'
        f'<h2>筛选补图</h2><ul>{variant_links}</ul>', encoding='utf-8')
