"""Train joystick-only native-frame PVKF + HMM and replay recorded BCI cursor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import date as calendar_date
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from kao_hmm_cv import Session, geometry, scan, write_csv
from bci_data_analysis_gui.core.catalog import run_folder


def metadata(root, recording):
    owner = run_folder(recording.path)
    config_path = next((p for p in (owner/'task_config.json', owner/'config/task_config.json')
                        if p.is_file()), None) if owner else None
    config = json.loads(config_path.read_text(encoding='utf-8-sig')) if config_path else {}
    control = config.get('CONTROL', {})
    if control.get('BCI_ENABLED'):
        mode = 'bci'
    elif control.get('JOYSTICK_ENABLED') and control.get('BCI_ENABLED') is False:
        mode = 'joystick'
    elif control.get('BCI_ENABLED') is False or control.get('JOYSTICK_ENABLED') is False:
        mode = 'other'
    else:
        name = owner.name if owner else recording.relative
        mode = ('bci' if re.search(r'[-_]online(?:[-_/]|$)', name, re.I) else
                'archive_offline' if re.search(r'[-_]offline(?:[-_/]|$)|[-_]manual(?:[-_/]|$)', name, re.I)
                else 'unknown')
    csv_path = next((p for p in (owner/'trials.csv', owner/'behavior/trials.csv', owner/'csv/trials.csv')
                     if p.is_file()), None) if owner else None
    if csv_path is None and owner:
        csv_path = next(iter(sorted(owner.rglob('trials.csv'))), None)
    count = None
    if csv_path is not None:
        with csv_path.open(encoding='utf-8-sig', newline='') as file:
            count = sum(1 for _ in csv.DictReader(file))
    return dict(path=recording.relative, date=recording.date, task=recording.task_mode,
                run=owner.relative_to(root).as_posix() if owner else recording.relative,
                mode=mode, config=config_path.relative_to(root).as_posix() if config_path else None,
                behavioral_trials=count, reason=recording.reason,
                cursor_radius=config.get('CALCULATED', {}).get('CURSOR_SIZE_PX'),
                target_size=config.get('CALCULATED', {}).get('TARGET_SIZE_PX'),
                criterion=config.get('TASK_INFO', {}).get('ACQUISITION_CRITERION', 'center'),
                selection_mode=config.get('GRID_TASK', {}).get('SELECTION_MODE', 'unknown'),
                pulsate=config.get('VISUALS', {}).get('PULSATE_SCALE', 1.0))


def native(job):
    root, rec, cache = job
    row = metadata(root, rec)
    key = hashlib.sha256(rec.relative.encode()).hexdigest()[:16]
    row['cache'] = key
    if row['reason'] or row['mode'] not in ('joystick', 'archive_offline', 'bci'):
        return row
    path = cache / (key + '.npz')
    stat = rec.path.stat()
    signature = f'native-v1:{stat.st_size}:{stat.st_mtime_ns}'
    try:
        if path.exists():
            with np.load(path) as data:
                if str(data['signature']) == signature:
                    return dict(row, trials=len(data['trial_end']), period=float(data['period']))
        session = Session.load(rec)
        order = np.argsort(session.electrode_ids)
        nt = session.neural_times
        period = session.effective_frame_period
        fields = {k: [] for k in ('x', 'time', 'xy', 'fit_xy', 'goal', 'trial', 'seq')}
        ends, success, ids = [], [], []
        offset = 0
        for trial in session.trials:
            if not trial['complete'] or trial['incomplete_reason'] or trial['outcome'] not in ('success', 'miss'):
                continue
            idx = session.active_cursor(trial)
            ct = session.cursor_times[idx]
            start = trial['start']
            end = start + trial['acquire_time'] if trial['outcome'] == 'success' else trial['end']
            a, b = np.searchsorted(nt, (max(start, ct[0]), min(end, ct[-1])))
            if b - a < 2:
                continue
            times = nt[a:b]
            prev = np.searchsorted(ct, times, side='right') - 1
            keep = (times - ct[prev] <= max(.08, 3*period)) & np.r_[True, np.diff(times) > 0]
            times, prev = times[keep], prev[keep]
            if len(times) < 2:
                continue
            cursor = session.cursor[idx]
            xy = cursor[:, 2:4]
            seq = offset + np.cumsum(np.r_[True, np.diff(times) > max(1.8*period, .015)])
            offset = seq[-1]
            fields['x'].append(session.counts[a:b][keep][:, order])
            fields['time'].append(times-start)
            fields['xy'].append(xy[prev])
            fields['fit_xy'].append(np.column_stack([np.interp(times, ct, col) for col in xy.T]))
            fields['goal'].append(cursor[prev, 6:8])
            fields['trial'].append(np.full(len(times), len(ends), dtype=np.int32))
            fields['seq'].append(seq)
            ends.append(end-start)
            success.append(trial['outcome'] == 'success')
            ids.append(trial['trial_id'])
        if not ends:
            raise ValueError('No complete aligned trials')
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as file:
            np.savez_compressed(file, **{k: np.concatenate(v) for k, v in fields.items()},
                                trial_end=ends, success=success, trial_id=ids, period=period,
                                ids=session.electrode_ids[order], signature=signature)
        temp.replace(path)
        return dict(row, trials=len(ends), period=period)
    except Exception as exc:
        return dict(row, reason=f'{type(exc).__name__}: {exc}')


def extract(root, output, workers):
    cache = output/'cache'
    cache.mkdir(parents=True, exist_ok=True)
    records, notice = scan(root)
    jobs = [(root, r, cache) for r in records if '2026-11-01' <= r.date <= '2026-12-31']
    print(f'{len(jobs)} XDFs {notice}', flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for row in pool.map(native, jobs):
            rows.append(row)
            print(row, flush=True)
    (output/'inventory.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')



# Thresholds are fixed before any BCI evaluation. Hold durations use native-frame time.
POLICIES = (
    ('qda120_080_040', 'qda120', .80, .040, False),
    ('qda120_090_060', 'qda120', .90, .060, False),
    ('qda120_095_100', 'qda120', .95, .100, False),
    ('lda120_080_040', 'lda120', .80, .040, False),
    ('lda250_080_040', 'lda250', .80, .040, False),
    ('lda250_090_060', 'lda250', .90, .060, False),
    ('lda250_080_040_slow', 'lda250', .80, .040, True),
    ('hold250_080_040', 'hold250', .80, .040, False),
    ('hold250_080_040_slow', 'hold250', .80, .040, True),
    ('qda120_095_020', 'qda120', .95, .020, False),
    ('lda250_080_040_release', 'lda250', .80, .040, 'release'),
    ('hold250_080_040_release', 'hold250', .80, .040, 'release'),
    ('supervised_hold_080_040', 'supervised_hold', .80, .040, False),
    ('supervised_hold_090_060', 'supervised_hold', .90, .060, False),
    ('supervised_hold_080_040_release', 'supervised_hold', .80, .040, 'release'),
)


def archived_modes(root, rows):
    """Resolve legacy offline control from the archive's notes or runtime log."""
    for row in rows:
        if row['mode'] != 'archive_offline':
            continue
        directory = root / row['run']
        if not directory.is_dir():
            continue
        candidates = [*directory.glob('*.txt'), *directory.glob('logs/*.log'), *directory.glob('*.log')]
        for candidate in sorted(set(candidates)):
            with candidate.open(encoding='utf-8-sig', errors='replace') as file:
                for line in file:
                    if '摇杆离线采集' in line or 'Control enabled for: Joystick only' in line:
                        row['mode'] = 'joystick'
                        row['control_evidence'] = candidate.relative_to(root).as_posix()
                        break
            if row['mode'] == 'joystick':
                break


def cached(output, row, ids=None):
    with np.load(output/'cache'/(row['cache']+'.npz')) as file:
        data = {key: file[key] for key in file.files if key not in ('signature', 'x')}
        if ids is not None:
            data['x'] = file['x'][:, np.searchsorted(data['ids'], ids)]
    return data


def geometry_for(data, row):
    grid = geometry(data, row)
    delta = np.abs(data['xy'] - data['goal'])
    radius = row['cursor_radius'] or 0.
    criterion = row['criterion']
    if row['task'] == 'grid':
        if grid is None:
            return None, None
        _, half, _, _ = grid
        # The physical square is one lattice cell. Apply the saved acquisition criterion.
        if row['selection_mode'] == 'standard':
            hit = (delta < half).all(1)
        elif criterion == 'touch':
            hit = (np.maximum(delta - half, 0.) ** 2).sum(1) <= radius**2
        elif criterion == 'inside':
            hit = (delta + radius <= half).all(1)
        else:
            hit = (delta <= half).all(1)
        return grid, hit
    if not row['target_size']:
        return None, None
    half = row['target_size'] / 2
    if criterion == 'inside':
        half = max(0., half - radius)
    elif criterion == 'touch':
        half += radius
    return None, (delta**2).sum(1) <= half**2


def starts_ends(values):
    starts = np.r_[0, np.flatnonzero(np.diff(values)) + 1]
    return zip(starts, np.r_[starts[1:], len(values)])


def fit_pvkf(output, source, ids, trainer, smoother):
    parts = []
    for row in source:
        data = cached(output, row, ids)
        for start, end in starts_ends(data['seq']):
            if end - start < 8:
                continue
            t = data['time'][start:end]
            p = data['fit_xy'][start:end]
            _, v, _, _ = smoother(p, t, move_eps=1e-6, vel_window=11, vel_polyorder=2)
            parts.append(dict(trial_index=len(parts), neural=data['x'][start:end], position=p, velocity=v, lsl_time=t))
    parts = trainer.apply_behavior_lag(parts, 6)
    return trainer.fit_position_velocity_kalman_trials(
        parts, dt=trainer.estimate_dt(parts), process_jitter=1e-8, observation_jitter=1e-6,
        position_process_noise=0., diagonal_r=False, initial_covariance_scale=1.,
        metadata={'lag_bins': 6, 'n_samples': sum(len(p['neural']) for p in parts)})


def train_hmm(output, source, ids):
    from scipy.linalg import eigh, solve

    arrays, label_arrays, seqs = [], [], []
    offset = 0
    for row in source:
        data = cached(output, row, ids)
        arrays.append(data['x'])
        trial = data['trial']
        _, hit = geometry_for(data, row)
        remaining = data['trial_end'][trial] - data['time']
        success = data['success'][trial]
        labels = [success & (remaining <= .12), success & (remaining <= .25)]
        hold = labels[1].copy()
        if hit is not None:
            hold &= hit
        label_arrays.append(np.column_stack([*labels, hold]))
        seqs.append(data['seq'] + offset)
        offset += data['seq'][-1]
    x = np.concatenate(arrays).astype(np.float32)
    labels = np.concatenate(label_arrays)
    seq = np.concatenate(seqs)
    mean = x.mean(0)
    x -= mean
    count = min(5, len(ids))
    covariance = x.T @ x / len(x)
    _, axes = eigh(covariance, subset_by_index=(len(ids) - count, len(ids) - 1))
    hold = labels[:, 2]
    fraction = hold.mean()
    contrast = x[hold].mean(0) - x[~hold].mean(0)
    within = covariance - fraction * (1 - fraction) * np.outer(contrast, contrast)
    ridge = .2 * max(float(np.trace(within) / len(ids)), 1e-5)
    supervised = solve(within + ridge * np.eye(len(ids)), contrast, assume_a='pos')
    supervised /= max(np.linalg.norm(supervised), 1e-12)
    axes = np.column_stack([axes, supervised]).astype(np.float32)
    projection = x @ axes
    contiguous = seq[:-1] == seq[1:]
    models = {}
    for name, index, shared in (('qda120', 0, False), ('lda120', 0, True),
                                 ('lda250', 1, True), ('hold250', 2, True),
                                 ('supervised_hold', 2, True)):
        z = projection[:, -1:] if name == 'supervised_hold' else projection[:, :-1]
        y = labels[:, index].astype(np.intp)
        transitions = np.ones((2, 2))
        np.add.at(transitions, (y[:-1][contiguous], y[1:][contiguous]), 1)
        transitions /= transitions.sum(1, keepdims=True)
        groups = [z[y == i] for i in range(2)]
        dimension = z.shape[1]
        if min(map(len, groups)) <= dimension:
            raise ValueError(f'Insufficient examples for {name}')
        mu = np.stack([g.mean(0) for g in groups])
        cov = np.stack([np.atleast_2d(np.cov(g.T)) for g in groups])
        if shared:
            pooled = np.average(cov, axis=0, weights=[len(g)-1 for g in groups])
            cov = np.stack([pooled, pooled])
        eye = np.eye(dimension)
        variance = np.trace(cov, axis1=1, axis2=2) / dimension
        cov = .95 * cov + (.05 * variance[:, None, None] + 1e-5) * eye
        models[name] = (transitions, mu, np.linalg.inv(cov), np.linalg.slogdet(cov)[1])
    return mean, axes, models


def predict(data, model):
    from kao_hmm_cv import posterior

    mean, axes, models = model
    projection = (data['x'].astype(np.float32) - mean) @ axes
    results = {}
    for name, (transition, mu, precision, logdet) in models.items():
        z = projection[:, -1:] if name == 'supervised_hold' else projection[:, :-1]
        delta = z[:, None, :] - mu
        logp = -.5 * (np.einsum('nsi,sij,nsj->ns', delta, precision, delta) + logdet)
        emission = np.exp(np.maximum(-700, logp-logp.max(axis=1, keepdims=True)))
        results[name] = posterior(emission, transition, data['seq'])
    return results


def first_clicks(data, posterior, threshold, hold_s, slow, grid):
    period = float(data['period'])
    frames = 1 if hold_s == 0 else max(1, round(hold_s / period))
    good = posterior > threshold
    if slow is True:
        # A trailing displacement gate can use cursor feedback without seeing the target.
        elapsed = data['time'][2:] - data['time'][:-2]
        distance = np.linalg.norm(data['xy'][2:] - data['xy'][:-2], axis=1)
        size = 2 * grid[1] if grid else 100.
        good[2:] &= (data['seq'][2:] == data['seq'][:-2]) & (distance <= size * elapsed.clip(0) * 2)
        good[:2] = False
    if slow == 'release':
        for start, end in starts_ends(data['trial']):
            xy = data['xy'][start:end]
            if grid:
                _, half, low, _ = grid
                cell = np.floor((xy - low + half) / (2 * half))
                departed = (cell != cell[0]).any(1)
            else:
                departed = np.linalg.norm(xy - xy[0], axis=1) >= 25
            good[start:end] &= np.logical_or.accumulate(departed)
    good_int = np.r_[0, np.cumsum(good)]
    finish = np.arange(frames - 1, len(good))
    begin = finish - frames + 1
    candidates = finish[(good_int[finish + 1] - good_int[begin] == frames)
                        & (data['seq'][finish] == data['seq'][begin])]
    indices = np.full(len(data['trial_end']), -1, int)
    _, first = np.unique(data['trial'][candidates], return_index=True)
    indices[data['trial'][candidates[first]]] = candidates[first]
    return indices


def score(data, row, scenario, train_day, source_task, prediction, trace):
    grid, hit = geometry_for(data, row)
    if grid:
        target_count, half, low, high = grid
        outside = ((data['xy'] < low-half) | (data['xy'] >= high+half)).any(1)
    else:
        target_count, outside = None, None
    n = len(data['trial_end'])
    methods = [('recorded_dwell', np.full(n, -1, int))]
    for name, emission, threshold, hold, slow in POLICIES:
        methods.append((name, first_clicks(data, prediction[emission], threshold, hold, slow, grid)))
    if hit is not None:
        trace['on_target'] = hit
    for method, clicks in methods:
        if method != 'recorded_dwell':
            trace[f'click_{method}'] = clicks
        for i, click in enumerate(clicks):
            x = y = tx = ty = None
            time = float(data['trial_end'][i])
            if method == 'recorded_dwell':
                result = 'correct' if data['success'][i] else 'recorded_miss'
            elif click < 0:
                result = 'no_click'
            else:
                x, y = map(float, data['xy'][click])
                tx, ty = map(float, data['goal'][click])
                time = float(data['time'][click])
                result = ('unscored' if hit is None else 'correct' if hit[click] else
                          'outside_grid' if grid and outside[click] else 'wrong_cell' if grid else 'off_target')
            yield dict(scenario=scenario, date=row['date'], train_date=train_day, task=row['task'],
                       train_task=source_task, path=row['path'], trial=int(data['trial_id'][i]),
                       trial_index=i, method=method, result=result, recorded_success=bool(data['success'][i]),
                       time_s=time, n_targets=target_count, geometry_available=hit is not None,
                       x=x, y=y, target_x=tx, target_y=ty)


def summarize_trials(trials, group_keys):
    from collections import defaultdict

    groups = defaultdict(list)
    for trial in trials:
        groups[tuple(trial[k] for k in group_keys)].append(trial)
    records = []
    for keys, rows in groups.items():
        scored = [r for r in rows if r['geometry_available']]
        ncorrect = sum(r['result'] == 'correct' for r in scored)
        fp = sum(r['result'] in ('wrong_cell', 'outside_grid', 'off_target') for r in scored)
        wrong = sum(r['result'] == 'wrong_cell' for r in scored)
        nclick = sum(r['result'] in ('correct', 'wrong_cell', 'outside_grid', 'off_target', 'unscored')
                     for r in rows) if rows[0]['method'] != 'recorded_dwell' else None
        grid = [r for r in scored if r['n_targets']]
        duration = sum(r['time_s'] + .04 for r in grid)
        net, gross, penalized = 0., 0., 0.
        for r in grid:
            correct = r['result'] == 'correct'
            err = r['result'] == 'wrong_cell'
            weight = np.log2(r['n_targets'] - 1)
            net += (int(correct) - int(err)) * weight
            penalized += (int(correct) - int(err or r['result'] == 'outside_grid')) * weight
            gross += int(correct) * np.log2(r['n_targets'])
        records.append(dict(zip(group_keys, keys), trials=len(rows), scored_trials=len(scored), clicks=nclick,
                            correct=ncorrect, fp=fp, wrong_cell=wrong, outside_grid=sum(
                                r['result'] == 'outside_grid' for r in scored),
                            unscored_clicks=sum(r['result'] == 'unscored' for r in rows),
                            no_click=sum(r['result'] == 'no_click' for r in rows),
                            fp_per_scored_click=fp/(fp+ncorrect) if nclick is not None and fp+ncorrect else None,
                            fp_per_scored_trial=fp/len(scored) if nclick is not None and scored else None,
                            hit_per_scored_trial=ncorrect/len(scored) if scored else None, grid_seconds=duration,
                            kao_bps=max(net, 0)/duration if duration else None,
                            net_bps_all_fp=max(penalized, 0)/duration if duration else None,
                            gross_bps=gross/duration if duration else None))
    return records
def fit_pair(output, models_dir, name, source, ids, trainer, smoother, replay_only):
    variants = tuple(dict.fromkeys(policy[1] for policy in POLICIES))
    fields = ('transition', 'mean', 'precision', 'logdet')
    hmm_path = models_dir/(name+'_hmm.npz')
    pvkf_path = models_dir/(name+'_pvkf_lag6.pkl')
    if replay_only:
        if not pvkf_path.is_file():
            raise FileNotFoundError(pvkf_path)
        with np.load(hmm_path) as saved:
            if not np.array_equal(saved['ids'], ids):
                raise ValueError(f'Mismatched electrode IDs in {hmm_path}')
            return saved['mean'], saved['axes'], {
                variant: tuple(saved[f'{variant}_{field}'] for field in fields) for variant in variants}
    model = train_hmm(output, source, ids)
    pvkf = fit_pvkf(output, source, ids, trainer, smoother)
    trainer.save_kalman_parameters(pvkf_path, pvkf)
    mean, axes, hmms = model
    np.savez(hmm_path, ids=ids, mean=mean, axes=axes, **{
        f'{variant}_{field}': value
        for variant, params in hmms.items()
        for field, value in zip(fields, params)})
    return model

def evaluate(root, output, cursor_tasks, replay_only=False):
    from collections import defaultdict
    import sys

    sys.path.insert(0, str(cursor_tasks.resolve()))
    from train import train_kf_from_processed_trials as trainer
    from train.process_xdf_and_train_kf import motion_only_smooth_velocity

    rows = json.loads((output/'inventory.json').read_text(encoding='utf-8'))
    archived_modes(root, rows)
    ready = [r for r in rows if not r['reason'] and r.get('trials')]
    sources = defaultdict(list)
    for row in ready:
        row['train_eligible'] = row['mode'] == 'joystick' and (row['behavioral_trials'] or row['trials']) > 50
        if row['train_eligible']:
            sources[row['date'], row['task']].append(row)
    for row in ready:
        with np.load(output/'cache'/(row['cache']+'.npz')) as file:
            row['ids'] = set(file['ids'].tolist())
    source_ids = {key: set.intersection(*(row['ids'] for row in group)) for key, group in sources.items()}
    models_dir, trace_dir = output/'models', output/'trajectories'
    models_dir.mkdir(exist_ok=True)
    trace_dir.mkdir(exist_ok=True)
    trial_results, pairs, fitted = [], [], {}
    for row in ready:
        if row['mode'] != 'bci':
            continue
        date, task = row['date'], row['task']
        same = (date, task)
        other_task = next((k for k in sources if k[0] == date and k[1] != task), None)
        others = sorted((k for k in sources if k[0] != date and k[1] == task),
                        key=lambda k: (abs((calendar_date.fromisoformat(k[0]) - calendar_date.fromisoformat(date)).days),
                                       k[0] > date, k[0]))
        cross = next((key for key in others if len(row['ids'] & source_ids[key]) >= 5), None)
        for scenario, key in (('same_day', same if same in sources else None),
                              ('cross_day', cross), ('same_day_other_task', other_task if same not in sources else None)):
            common = sorted(row['ids'] & source_ids[key]) if key else []
            pairing = dict(scenario=scenario, date=date, task=task, path=row['path'],
                           train_date=key[0] if key else None, train_task=key[1] if key else None,
                           train_runs=sorted({r['run'] for r in sources[key]}) if key else [],
                           train_trials=sum(r['trials'] for r in sources[key]) if key else 0,
                           test_trials=row['trials'], n_channels=len(common), model=None, reason='')
            pairs.append(pairing)
            if len(common) < 5:
                pairing['reason'] = 'No eligible source or fewer than five shared channels'
                continue
            identity = (key, tuple(common))
            ids = np.asarray(common)
            if identity not in fitted:
                name = f'{key[0]}_{key[1]}_{hashlib.sha256(ids.astype("<i4").tobytes()).hexdigest()[:12]}'
                print(f'Fitting {name}: {len(sources[key])} XDFs, {len(ids)} channels', flush=True)
                model = fit_pair(output, models_dir, name, sources[key], ids, trainer,
                                 motion_only_smooth_velocity, replay_only)
                fitted[identity] = name, model
            name, model = fitted[identity]
            pairing['model'] = name
            data = cached(output, row, ids)
            pred = predict(data, model)
            trace = {k: data[k] for k in ('time', 'trial', 'trial_id', 'xy', 'goal', 'trial_end', 'success')}
            trace.update({f'posterior_{k}': v.astype(np.float32) for k, v in pred.items()})
            trial_results.extend(score(data, row, scenario, key[0], key[1], pred, trace))
            np.savez_compressed(trace_dir/f'{scenario}_{row["cache"]}.npz', **trace)
    for row in rows:
        row.pop('ids', None)
    (output/'cohort.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    (output/'pairings.json').write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding='utf-8')
    if not trial_results:
        raise ValueError('No usable BCI/joystick cohort matched')
    write_csv(output/'trials.csv', trial_results)
    write_csv(output/'summary.csv', summarize_trials(trial_results, ('scenario', 'task', 'method')))
    write_csv(output/'by_date.csv', summarize_trials(trial_results, ('scenario', 'date', 'task', 'method')))
    write_csv(output/'by_xdf.csv', summarize_trials(trial_results, ('scenario', 'date', 'task', 'path', 'method')))
    by_scenario = {s: {p['path'] for p in pairs if p['scenario'] == s and p['model']}
                   for s in ('same_day', 'cross_day')}
    shared = set.intersection(*by_scenario.values())
    matched = [r for r in trial_results if r['scenario'] in by_scenario and r['path'] in shared]
    if matched:
        write_csv(output/'matched_same_vs_cross.csv', summarize_trials(matched, ('scenario', 'task', 'method')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--cursor-tasks', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--extract-only', action='store_true')
    mode.add_argument('--fit-only', action='store_true')
    mode.add_argument('--replay-only', action='store_true')
    args = parser.parse_args()
    if not (args.fit_only or args.replay_only):
        extract(args.root.resolve(), args.output, args.workers)
    if not args.extract_only:
        evaluate(args.root.resolve(), args.output, args.cursor_tasks, args.replay_only)
