"""Per-run artifacts shared by independently selected reports.

Layout under the pool root (report/individual_runs):

    计算/<YYYYMMDD>/<run folder>/<kind>/<signature>/   reusable computation: entry.json, result.json, data/
    绘图/<YYYYMMDD>/<run folder>/<report category>/     every per-run figure, named like the report

An artifact is a cache hit only when its computation files and its recorded figures in 绘图
are all present and match their SHA-256. Missing or changed figures rebuild that artifact,
so each report fills the gaps and skips everything already drawn.
"""
from contextlib import contextmanager
from pathlib import Path
import inspect,json,os,re,shutil,tempfile,time
from . import storage

COMPUTE = '计算'
DRAWING = '绘图'
FIGURE_SUFFIXES = ('.png', '.pdf', '.svg')
FORMAT = 'report-run-pool-v2'


def dependencies(*functions_or_paths):
    import hashlib
    return [dict(name=getattr(x,'__qualname__',str(x)),sha256=(
        hashlib.sha256(inspect.getsource(x).encode()).hexdigest() if callable(x)
        else storage.file_digest(Path(x)))) for x in functions_or_paths]


def file_inputs(files):
    return {name:dict(path=str(Path(p).resolve()),sha256=storage.recording_sha(p)) for name,p in sorted(files.items())}


def link_file(source,target):
    """Reports reference immutable pool files through hard links on the same volume."""
    source,target=Path(source),Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        if os.path.samefile(source,target):return 'hardlink'
        target.unlink()
    try:os.link(source,target);return 'hardlink'
    except OSError:shutil.copy2(source,target);return 'copy'


def atomic_json(path,value):
    """Replace metadata without modifying any hard-linked original cache file."""
    path=Path(path);handle,name=tempfile.mkstemp(prefix='.metadata_',dir=path.parent)
    os.close(handle);temp=Path(name)
    try:
        temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=True,default=storage.jsonable),encoding='utf-8')
        os.replace(temp,path)
    finally:temp.unlink(missing_ok=True)


def run_location(run):
    """(date, run folder name) of a run folder, a recording inside it, or a day folder."""
    from .core.catalog import RUN_PREFIX, day_folder, run_folder
    path=Path(str(run))
    dated=lambda name:re.fullmatch(r'\d{8}|\d{4}-\d{2}-\d{2}|\d{4}',name)
    folder=path if RUN_PREFIX.match(path.name) else run_folder(path)
    day=path if dated(path.name) else day_folder(path)
    date=day.name.replace('-','') if day else 'undated'
    if folder is not None:name=folder.name
    elif day is not None and day==path:name='_day'
    else:name=storage.slug(path.stem if path.suffix else path.name,60)
    return date,name


def organize_artifact(folder):
    """Within a fresh artifact: figures under figures/, numeric files under data/."""
    folder=Path(folder);mapping={}
    for path in list(folder.rglob('*')):
        if not path.is_file() or path.name=='entry.json':continue
        relative=path.relative_to(folder).as_posix();suffix=path.suffix.lower()
        if relative=='result.json' or suffix=='.md':target=relative
        elif relative=='data.json':target='data/calculation.json'
        elif relative.startswith('data/'):target=relative
        elif suffix in FIGURE_SUFFIXES:
            target=relative if relative.startswith('figures/') else 'figures/'+relative
        else:target='data/'+relative
        mapping[relative]=target
    for old,new in mapping.items():
        if old==new:continue
        source,target=folder/old,folder/new
        assert source.resolve().is_relative_to(folder.resolve()) and target.resolve().is_relative_to(folder.resolve())
        target.parent.mkdir(parents=True,exist_ok=True)
        assert not target.exists(),f'Artifact path collision: {target}'
        source.rename(target)
    def translate(value):
        if isinstance(value,str):return mapping.get(value,value)
        if isinstance(value,list):return [translate(v) for v in value]
        if isinstance(value,dict):return {mapping.get(k,k):translate(v) for k,v in value.items()}
        return value
    for path in folder.rglob('*.figure.json'):
        value=json.loads(path.read_text(encoding='utf-8'));updated=translate(value)
        if updated!=value:atomic_json(path,updated)
    record_path=folder/'result.json'
    if record_path.exists():
        record=translate(json.loads(record_path.read_text(encoding='utf-8')))
        # Figures move to 绘图; the computation copy indexes only the files it keeps.
        record['digests']={relative:storage.file_digest(folder/relative) for relative in record['digests']
                           if not relative.startswith('figures/')}
        atomic_json(record_path,record)
    _remove_empty_dirs(folder)
    return mapping


def _remove_empty_dirs(folder):
    for path in sorted((p for p in Path(folder).rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):
        if not any(path.iterdir()):path.rmdir()


class RunPool:
    def __init__(self,root,*,refresh=False):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.events=[];self._validated={};self.refresh=refresh

    @contextmanager
    def _lock(self,key):
        folder=self.root/'_meta/locks';folder.mkdir(parents=True,exist_ok=True)
        with (folder/(key+'.lock')).open('a+b') as stream:
            stream.seek(0,2)
            if not stream.tell():stream.write(b'0');stream.flush()
            stream.seek(0)
            if os.name=='nt':
                import msvcrt
                while True:
                    try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1);break
                    except OSError:time.sleep(.1)
                try:yield
                finally:stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(stream,fcntl.LOCK_EX)
                try:yield
                finally:fcntl.flock(stream,fcntl.LOCK_UN)

    def location(self,kind,run,signature):
        date,name=run_location(run)
        return self.root/COMPUTE/date/name/storage.slug(kind,40)/signature[:20]

    def drawing_folder(self,run,category):
        date,name=run_location(run)
        return self.root/DRAWING/date/name/Path(category)

    def _check(self,path,digest):
        stat=path.stat();key=(str(path),stat.st_size,stat.st_mtime_ns)
        if self._validated.get(key)!=digest:
            if storage.file_digest(path)!=digest:return False
            self._validated[key]=digest
        return True

    def _valid(self,folder):
        try:
            manifest=json.loads((folder/'entry.json').read_text(encoding='utf-8'))
            if manifest.get('format')!=FORMAT or manifest['signature'][:20]!=folder.name:return False
            for relative,digest in manifest['digests'].items():
                path=folder/relative
                if not path.resolve().is_relative_to(folder.resolve()) or not self._check(path,digest):return False
            for relative,figure in manifest.get('figures',{}).items():
                path=self.root/figure['path']
                if not path.resolve().is_relative_to(self.root/DRAWING) or not self._check(path,figure['sha256']):return False
            return bool(manifest['digests'])
        except (OSError,ValueError,KeyError):return False

    def _identity(self,kind,run,inputs):
        identity=dict(format=FORMAT,kind=kind,run=str(run),inputs=storage.jsonable(inputs))
        return identity,storage.fingerprint(identity)

    def lookup(self,kind,run,inputs):
        if self.refresh:return None
        _,signature=self._identity(kind,run,inputs)
        folder=self.location(kind,run,signature)
        return folder if self._valid(folder) else None

    def _draw(self,temp,run,category,stem):
        """Move the fresh artifact's figures to 绘图, replacing (not rewriting) older files."""
        target=self.drawing_folder(run,category);figures={}
        source=temp/'figures'
        if not source.is_dir():return figures
        for path in sorted(p for p in source.rglob('*') if p.is_file()):
            relative=path.relative_to(temp).as_posix()
            name='_'.join(path.relative_to(source).parts)
            destination=target/(f'{stem}_{name}' if stem else name)
            destination.parent.mkdir(parents=True,exist_ok=True)
            # Reports hard-link drawings; unlinking first leaves their copies untouched.
            destination.unlink(missing_ok=True)
            path.rename(destination)
            figures[relative]=dict(path=destination.relative_to(self.root).as_posix(),sha256=storage.file_digest(destination))
        shutil.rmtree(source)
        return figures

    def get(self,kind,run,inputs,build,*,figures=None,stem=None):
        """figures: report category whose 绘图 folder receives this artifact's figures.
        stem: file-name prefix separating several recordings of one run."""
        identity,signature=self._identity(kind,run,inputs)
        folder=self.location(kind,run,signature);parent=folder.parent
        with self._lock(signature):
            hit=not self.refresh and self._valid(folder)
            if not hit:
                parent.mkdir(parents=True,exist_ok=True)
                temp=Path(tempfile.mkdtemp(prefix='.building_',dir=parent))
                try:
                    data=build(temp)
                    # Python cache preserves NaN; it must never turn missing observations into zero.
                    (temp/'data.json').write_text(json.dumps(data,ensure_ascii=False,allow_nan=True,default=storage.jsonable),encoding='utf-8')
                    organize_artifact(temp)
                    drawn=self._draw(temp,run,figures or 'figures',stem)
                    digests={p.relative_to(temp).as_posix():storage.file_digest(p) for p in temp.rglob('*') if p.is_file()}
                    (temp/'entry.json').write_text(json.dumps(dict(identity,signature=signature,digests=digests,figures=drawn),ensure_ascii=False,indent=2),encoding='utf-8')
                    if folder.exists():
                        assert folder.resolve().is_relative_to(self.root)
                        shutil.rmtree(folder)
                    os.rename(temp,folder)
                finally:
                    if temp.exists():shutil.rmtree(temp)
            data=json.loads((folder/'data/calculation.json').read_text(encoding='utf-8'))
        self.events.append(dict(kind=kind,run=str(run),signature=signature,folder=str(folder),cached=hit))
        return data,folder,hit

    def figure_paths(self,folder):
        """Original artifact path (e.g. figures/x.png) → its drawing in 绘图."""
        manifest=json.loads((Path(folder)/'entry.json').read_text(encoding='utf-8'))
        return {relative:self.root/figure['path'] for relative,figure in manifest.get('figures',{}).items()}

    def publish(self,folder,target,extensions=None):
        """Hard-link an artifact's data files and drawings into a report folder."""
        manifest=json.loads((Path(folder)/'entry.json').read_text(encoding='utf-8'));paths=[]
        sources=[(relative,Path(folder)/relative) for relative in manifest['digests']]
        sources+=[(relative,self.root/figure['path']) for relative,figure in manifest.get('figures',{}).items()]
        for relative,source in sources:
            if relative.replace('\\','/') in ('data/calculation.json','result.json'):continue
            if extensions and Path(relative).suffix not in extensions:continue
            parts=Path(relative).parts
            published=Path(*parts[1:]) if parts[0] in ('figures','data') else Path(relative)
            path=Path(target)/published
            mode=link_file(source,path);paths.append(path)
            if mode=='copy':self.events.append(dict(kind='copy_fallback',target=str(path)))
        return paths

    def section(self,entry,category):
        """Pool a single-run section result: tables to 计算, figures to 绘图/<category>."""
        record=entry['record'];source=Path(entry['folder']);run=entry['job']['recordings'][0]
        def build(folder):
            for relative in [*record['digests'],'result.json']:
                if relative in record['digests'] and storage.file_digest(source/relative)!=record['digests'][relative]:
                    raise ValueError(f'Cached section file failed integrity check: {source/relative}')
                link_file(source/relative,folder/relative)
            return dict(original_folder=str(source),section=record['section'],signature=record['signature'])
        stem=Path(run).stem if Path(run).suffix else None
        _,folder,hit=self.get('section_'+entry['job']['section'],run,dict(signature=record['signature']),build,
                              figures=category,stem=stem)
        return folder

    def manifest(self):
        return dict(root=str(self.root),hits=sum(bool(e.get('cached')) for e in self.events),
                    misses=sum(e.get('cached') is False for e in self.events),entries=self.events,
                    layout=f'{COMPUTE}/<date>/<run>/<kind>/<signature> for computation; {DRAWING}/<date>/<run>/<category> for figures',
                    storage='Reports hard-link pool files on the same volume and copy only when hard links are unavailable.')
