"""Daily chip status from the first run with usable XDF neural data."""
from pathlib import Path
import json,re
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from . import config as C,storage
from .core.catalog import day_folder,run_folder,RUN_PREFIX
from .core.channels import read_layout
from .core.xdf_io import load_streams,electrode_ids
from .core.style import finish_figure
from .report_layout import CATEGORIES

SHANK_COLORS=('#FF5722','#8BC34A','#00BCD4','#F44336','#9C27B0','#FF9800','#4CAF50','#2196F3')

def first_run(day):
    candidates=[p for p in Path(day).iterdir() if p.is_dir() and RUN_PREFIX.match(p.name)]
    return min(candidates,key=lambda p:(int(RUN_PREFIX.match(p.name)['number']),RUN_PREFIX.match(p.name)['part'] or '',p.name)) if candidates else None


def first_usable_run(day,pool=None,*,allowed_folders=None):
    """Skip missing/broken recordings, retaining actual run identity and cache reuse.

    allowed_folders=None considers every run folder; otherwise only the given run folders."""
    allowed=None if allowed_folders is None else {Path(p).resolve() for p in allowed_folders}
    candidates=sorted((p for p in Path(day).iterdir() if p.is_dir() and RUN_PREFIX.match(p.name)
                       and (allowed is None or p.resolve() in allowed)),
        key=lambda p:(int(RUN_PREFIX.match(p.name)['number']),RUN_PREFIX.match(p.name)['part'] or '',p.name))
    skipped=[];first_unavailable=None
    def load(folder):
        if pool:
            def build(staged):
                values,info=first_run_status(folder)
                return dict(values=values.tolist(),info=info)
            data,bundle,_=pool.get('BGA_data',folder or day,bga_data_inputs(folder),build)
            return np.asarray(data['values'],float),data['info'],bundle
        values,info=first_run_status(folder)
        return values,info,None
    for folder in candidates:
        if not any(folder.rglob('*.xdf')):
            skipped.append(dict(run_folder=str(folder),status='no_xdf'));continue
        values,info,bundle=load(folder)
        if np.isfinite(values).any():return folder,values,info,bundle,skipped
        skipped.append(dict(run_folder=str(folder),status=info['status'],notes=info['notes']))
        if first_unavailable is None:first_unavailable=(folder,values,info,bundle)
    if first_unavailable is not None:return (*first_unavailable,skipped)
    folder=candidates[0] if candidates else None
    values,info,bundle=load(folder)
    return folder,values,info,bundle,skipped

def first_run_status(folder):
    values=np.full(1024,np.nan);sources=[]
    files=sorted(Path(folder).rglob('*.xdf')) if folder else []
    status='no_xdf' if not files else 'ok';notes=[]
    for path in files:
        try:
            streams,_=load_streams(path)
            if 'spike_counts' not in streams:
                notes.append(f'{path.name}: no spike_counts');continue
            stream=streams['spike_counts'];counts=np.asarray(stream['time_series']);ids=electrode_ids(stream)
            if counts.ndim!=2 or counts.shape[1]!=len(ids) or not len(counts) or not np.isfinite(counts).all():raise ValueError('invalid spike matrix')
            if ids.max()>1024 or counts.min()<0 or counts.max()>3 or not np.array_equal(counts,np.rint(counts)):raise ValueError('invalid channel IDs or non-2-bit codes')
            values[ids-1]=np.fmax(values[ids-1],counts.max(axis=0))
            sources.append(dict(path=str(path),sha256=storage.file_digest(path),frames=len(counts),channels=len(ids)))
        except Exception as exc:notes.append(f'{path.name}: {exc}')
    if files and not sources:status='unavailable'
    elif sources and notes:status='partial_xdf_coverage'
    return values,dict(status=status,run_folder=str(folder) if folder else None,sources=sources,notes=notes)

def bga_figure(layout,values,date,run,status):
    # Exact typography/layout from bga_shanks/restyle_all.py. This requested
    # reference style takes precedence over the general 18/14/11 export policy.
    fig=Figure(figsize=(16,13.6));ax=fig.subplots()
    fig._preserve_schematic_fonts=True
    fig._schematic_legacy_finished=True
    coords=layout['bga_position'];x=coords[:,1]+(coords[:,1]>=20);y=coords[:,0]+(coords[:,0]>=16)
    shanks=layout['position'][:,1];face=_status_colors(layout,values)
    ax.scatter(x,y,s=245,c=face,edgecolors='none',zorder=3)
    for ch in range(1024):
        dark=face[ch]=='#000000' or (face[ch]!='#BFC4CA' and shanks[ch] in (3,4))
        ax.text(x[ch],y[ch],str(ch),ha='center',va='center',fontsize=5.8,
                color='white' if dark else '#17212B',zorder=4)
    ax.set(xlim=(.3,39.7),ylim=(.25,31.75),xlabel='BGA Col',ylabel='BGA Row',aspect='equal')
    ax.invert_yaxis()
    ax.set_xticks(np.arange(1,39)+(np.arange(1,39)>=20),np.arange(1,39))
    ax.set_yticks(np.arange(1,31)+(np.arange(1,31)>=16),np.arange(1,31))
    ax.grid(color='#ECECEC',linewidth=.65);ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_linewidth(.6)
    ax.xaxis.label.set_fontsize(20);ax.yaxis.label.set_fontsize(20)
    ax.xaxis.label.set_color('black');ax.yaxis.label.set_color('black');ax.tick_params(labelsize=9,colors='black')
    fig.suptitle(f'Tianshu 3.0 - BGA Package · {run}',fontsize=18,fontweight='bold',y=.97,color='#17212B')
    _status_legend(fig,values,status,ncol=5,anchor=(.54,.015))
    if status not in ('ok','partial_xdf_coverage'):
        fig.text(.5,.003,'No usable XDF neural data found in any run of this day.',ha='center',fontsize=8,color='#17212B')
    fig.subplots_adjust(left=.075,right=.985,top=.91,bottom=.11)
    from matplotlib.text import Text
    for text in fig.findobj(Text):text.set_fontfamily('DejaVu Sans')
    return fig

def _status_colors(layout,values):
    """BGA colors: any nonzero code → Shank color, observed all-zero → black, untransmitted → grey."""
    shanks=layout['position'][:,1];observed=np.isfinite(values)
    return ['#BFC4CA' if not observed[ch] else '#000000' if values[ch]==0 else SHANK_COLORS[shanks[ch]] for ch in range(1024)]


def _status_legend(fig,values,status,*,ncol,anchor):
    observed=np.isfinite(values)
    handles=[Line2D([],[],ls='',marker='o',markersize=5,color=color,label=f'Shank {i+1}') for i,color in enumerate(SHANK_COLORS)]
    missing_label='Not transmitted' if status in ('ok','partial_xdf_coverage') else 'Data unavailable'
    handles += [Line2D([],[],ls='',marker='o',markersize=5,color=color,label=label) for color,label in (
        ('#000000',f'All codes = 0 ({int((observed&(values==0)).sum())})'),
        ('#BFC4CA',f'{missing_label} ({int((~observed).sum())})'))]
    fig.legend(handles=handles,ncol=ncol,frameon=False,loc='lower center',bbox_to_anchor=anchor,handletextpad=.4,columnspacing=1.4,fontsize=10,labelcolor='#17212B')


def shank_figure(layout,values,run,status):
    """The BGA figure's channel states on the physical 8-shank layout (Electrode #1 at the bottom)."""
    from .core.channels import ELECTRODE_SITE_TICKS
    fig=Figure(figsize=(9,24));ax=fig.subplots()
    fig._preserve_schematic_fonts=True
    fig._schematic_legacy_finished=True
    xy=layout['position'];face=_status_colors(layout,values)
    ax.scatter(xy[:,1]+1.03,xy[:,0]+1,s=30,c=face,edgecolors='none',zorder=3)
    for ch,(site,shank) in enumerate(xy):
        ax.text(shank+1-.08,site+1,str(ch),ha='right',va='center',fontsize=7,color='#17212B')
    ax.set(xlim=(.15,8.45),ylim=(-2,128.7),ylabel='Electrode #')
    ax.set_xticks(range(1,9),[f'Shank {s}' for s in range(1,9)])
    ax.xaxis.tick_top();ax.set_yticks(ELECTRODE_SITE_TICKS)
    ax.tick_params(axis='both',length=0,colors='black');ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#e7edf2',linewidth=.7);ax.set_axisbelow(True)
    fig.suptitle(f'Tianshu 3.0 - Shank electrodes · {run}',fontsize=14,fontweight='bold',y=.985,color='#17212B')
    _status_legend(fig,values,status,ncol=4,anchor=(.5,.003))
    fig.subplots_adjust(left=.1,right=.98,top=.955,bottom=.04)
    if status not in ('ok','partial_xdf_coverage'):
        fig.text(.5,.0,'No usable XDF neural data found in any run of this day.',ha='center',fontsize=8,color='#17212B')
    from matplotlib.text import Text
    for text in fig.findobj(Text):text.set_fontfamily('DejaVu Sans')
    return fig


def bga_data_inputs(folder):
    from .report_run_pool import dependencies,file_inputs
    inventory={str(p.relative_to(folder)):p for p in sorted(folder.rglob('*.xdf'))} if folder else {}
    return dict(files=file_inputs(inventory),code=dependencies(first_run_status,Path(__file__).parent/'core/xdf_io.py'))


def render_daily_bga(work,report,font_percent=100,send=lambda *a,**k:None,*,pool=None):
    layout=read_layout(report.get('layout_path') or C.DEFAULT_LAYOUT_XLSX)
    if layout is None or layout.get('bga_position') is None:return dict(days=[],skipped='No BGA coordinates in workbook')
    excluded={d.replace('-','') for d in report.get('analysis_excluded_dates',[])}
    paths=[r['path'] for r in report.get('recordings',report.get('selection',[]))]
    allowed = None
    if report.get('run_filter') is not None:
        allowed = {folder for p in paths if (folder := run_folder(Path(p))) is not None}
    paths+=report.get('offline_behavior_folders',[])+report.get('online_behavior_folders',[])
    paths += [r['folder'] for key in ('offline_behavior','online_behavior') for r in report.get(key,{}).get('runs',[])]
    days={day_folder(Path(p)) for p in paths};days={p for p in days if p and p.name.replace('-','') not in excluded}
    # Only the last report day; allowed_folders restricts it to runs that passed the trial filter.
    days={max(days,key=lambda p:p.name.replace('-',''))} if days else set()
    out=Path(work)/CATEGORIES[1];out.mkdir(parents=True,exist_ok=True)
    result=dict(layout_path=layout['source'],layout_sha256=storage.file_digest(layout['source']),style_reference=str(C.BGA_SHANK_PROJECTION.parent/'bga_shanks/BGA_20261111_run006_status.png'),color_policy='Any nonzero code: solid Shank color; observed all-zero: black; untransmitted: #BFC4CA. No colored outlines.',policy='Last selected day only: first run in run-ID order with usable XDF spike data among the runs that passed the report trial filter. Skip runs without XDF or readable spike data; record selected run and skipped candidates. Entire received spike stream, independent of task-marker availability.',excluded_dates=sorted(excluded),days=[])
    for day in sorted(days):
        folder,values,info,data_folder,skipped=first_usable_run(day,pool,allowed_folders=allowed)
        if pool:from .report_run_pool import dependencies
        date=day.name;run=folder.name if folder else 'No run folder'
        if folder and (match := RUN_PREFIX.match(folder.name)):
            from .core.run_config import configured_run_name
            run=configured_run_name(folder,match['number'],match['task'],match['mode'],part=match['part'])
        stem=out/f'BGA_{date}_first_run'
        # Same channel states on the physical 8-shank layout.
        shank_stem=out/f'Shank_{date}_first_run'
        def draw(staged):
            target=staged/stem.name
            for figure,name in ((bga_figure(layout,values,date,run,info['status']),target),
                                (shank_figure(layout,values,run,info['status']),staged/shank_stem.name)):
                finish_figure(figure,font_percent)
                for ext in ('png','pdf','svg'):figure.savefig(name.with_suffix('.'+ext),dpi=220 if ext=='png' else None)
                figure.clear()
            data=[dict(channel_0based=ch,shank=int(layout['position'][ch,1])+1,bga_row=int(layout['bga_position'][ch,0]),bga_col=int(layout['bga_position'][ch,1]),observed=bool(np.isfinite(values[ch])),max_code=int(values[ch]) if np.isfinite(values[ch]) else '') for ch in range(1024)]
            storage.write_csv(target.with_suffix('.csv'),data,[result['policy'],f'first run: {folder}',f'status: {info["status"]}'])
            return {}
        if pool:
            _,bundle,hit=pool.get('BGA_figures',folder or day,dict(data=data_folder.name,layout_sha256=result['layout_sha256'],date=date,run=run,colors=SHANK_COLORS,code=dependencies(bga_figure,shank_figure,_status_colors,_status_legend)),draw,figures=CATEGORIES[1])
            pool.publish(bundle,out)
            send('message',message=f'BGA {"缓存复用" if hit else "首次生成"}: {date} {run}')
        else:draw(out)
        result['days'].append(dict(date=date,**info,skipped_candidates=skipped,transmitted_channels=int(np.isfinite(values).sum()),files={ext:str(stem.with_suffix('.'+ext).relative_to(work)) for ext in ('png','pdf','svg','csv')},
                                   shank_files={ext:str(shank_stem.with_suffix('.'+ext).relative_to(work)) for ext in ('png','pdf','svg')}))
        send('message',message=f'BGA first run: {date} {run}, {info["status"]}')
    (Path(work)/'bga_daily_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result
