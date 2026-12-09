"""Kao-style grouped HMM evaluation for archived CursorTasks XDF recordings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import re
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bci_data_analysis_gui.core.catalog import scan
from bci_data_analysis_gui.core.session import Session

BIN = 0.04
INTER_TRIAL_S = 0.04


def extract(job):
    recording, directory = job
    key = hashlib.sha256(recording.relative.encode()).hexdigest()[:16]
    dest = directory / f'{key}.npz'
    stat = recording.path.stat()
    signature = f'{stat.st_size}:{stat.st_mtime_ns}'
    row = dict(path=recording.relative, date=recording.date, task=recording.task_mode,
               online=recording.online, cache=key, reason=recording.reason)
    if row['reason']:
        return row
    try:
        if dest.exists():
            with np.load(dest) as cached:
                if str(cached['signature']) == signature:
                    return dict(row, trials=int(cached['n_trials']), bins=len(cached['trial']))
        s = Session.load(recording)
        order = np.argsort(s.electrode_ids)
        nt = s.neural_times
        features, times, positions, targets, velocities, trials, labels, delays = ([] for _ in range(8))
        for trial in s.trials:
            if (not trial['complete'] or trial['incomplete_reason']
                    or trial['outcome'] not in ('success', 'miss')):
                continue
            idx = s.active_cursor(trial)
            ct = s.cursor_times[idx]
            cursor = s.cursor[idx]
            start = trial['start']
            end = start + trial['acquire_time'] if trial['outcome'] == 'success' else trial['end']
            end = min(end, ct[-1] + BIN)
            edges = start + BIN * np.arange(1 + max(0, int((end - start) / BIN)))
            if len(edges) < 3:
                continue
            boundary = np.searchsorted(nt, edges)
            a, b = boundary[[0, -1]]
            if b == a:
                continue
            counts = s.counts[a:b, :][:, order]
            prefix = np.vstack([np.zeros((1, counts.shape[1]), np.int32), counts.cumsum(0, dtype=np.int32)])
            right = edges[1:]
            current = np.searchsorted(ct, right, side='right') - 1
            previous = np.searchsorted(ct, edges[:-1], side='right') - 1
            valid = (current >= 0) & (previous >= 0) & (np.diff(boundary) > 0)
            valid &= right - ct[current] <= 2 * BIN
            valid &= edges[:-1] - ct[previous] <= 2 * BIN
            if not valid.any():
                continue
            xy = cursor[current, 2:4]
            goal = cursor[current, 6:8]
            # The final acquisition window is a proxy when the true hold state is absent.
            stop = ((end - right <= 0.12) & (trial['outcome'] == 'success'))
            features.append(np.diff(prefix[boundary - a], axis=0)[valid].astype(np.float32))
            times.append((right - start)[valid])
            positions.append(xy[valid])
            targets.append(goal[valid])
            velocities.append(((xy - cursor[previous, 2:4]) / BIN)[valid])
            trials.append(np.full(valid.sum(), trial['trial_index'], dtype=np.int32))
            labels.append(stop[valid])
            delays.append(np.full(valid.sum(), end - start))
        if not features:
            raise ValueError('No complete trials with aligned spike and cursor bins')
        temporary = dest.with_suffix('.tmp')
        with temporary.open('wb') as file:
            np.savez_compressed(file, x=np.concatenate(features), time=np.concatenate(times),
                                xy=np.concatenate(positions), goal=np.concatenate(targets),
                                velocity=np.concatenate(velocities), trial=np.concatenate(trials),
                                stop=np.concatenate(labels), end=np.concatenate(delays),
                                ids=s.electrode_ids[order], signature=signature, n_trials=len(features))
        temporary.replace(dest)
        return dict(row, trials=len(features), bins=sum(map(len, trials)))
    except Exception as exc:
        return dict(row, reason=f'{type(exc).__name__}: {exc}')


def prepare(root, output, workers):
    directory = output / 'cache'
    directory.mkdir(parents=True, exist_ok=True)
    records, notice = scan(root)
    selected = [r for r in records if '2026-11-01' <= r.date <= '2026-12-31']
    print(f'{len(selected)} recordings {notice}', flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(extract, ((r, directory) for r in selected)):
            rows.append(row)
            print(row, flush=True)
    (output / 'inventory.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf8')
    return rows



def sequence(data):
    time, trial = data['time'], data['trial']
    return np.cumsum(np.r_[True, (np.diff(trial) != 0) | (np.diff(time) > BIN * 1.5)])


def geometry(data, row):
    if row['task'] != 'grid':
        return None
    x, y = (np.unique(np.round(data['goal'][:, i], 3)) for i in (0, 1))
    if min(len(x), len(y)) < 2 or max(len(x), len(y)) > 20:
        return None
    spacing = np.min(np.r_[np.diff(x), np.diff(y)])
    shape = re.search(r'-(\d+)x(\d+)(?:-|/)', row['path'])
    if shape:
        rows, cols = map(int, shape.groups())
        size = np.array([cols, rows])
        center_limit = (size - 1) * spacing / 2
        if all(np.allclose((axis + limit) / spacing, np.rint((axis + limit) / spacing), atol=0.002)
               and np.max(np.abs(axis)) <= limit + 0.02 for axis, limit in zip((x, y), center_limit)):
            return rows * cols, spacing / 2, -center_limit, center_limit
        return None
    if not np.allclose(np.r_[np.diff(x), np.diff(y)], spacing, atol=0.02):
        return None
    if not np.allclose([x.min(), y.min()], -np.array([x.max(), y.max()]), atol=0.02):
        return None
    return len(x) * len(y), spacing / 2, np.array([x.min(), y.min()]), np.array([x.max(), y.max()])


def states(data, grid):
    stop = data['stop'].copy()
    if grid is not None:
        _, half_width, _, _ = grid
        # Reject bins outside the intended target during the final acquisition window.
        stop &= (np.abs(data['xy'] - data['goal']) <= half_width).all(axis=1)
    return stop.astype(np.intp)


def load_cache(output, row, ids=None):
    with np.load(output / 'cache' / (row['cache'] + '.npz')) as cached:
        data = {name: cached[name] for name in cached.files if name not in ('signature', 'n_trials')}
        if ids is not None:
            data['x'] = data['x'][:, np.searchsorted(data['ids'], ids)]
        return data


def fit_projected(features, states_, velocities, sequences):
    from bci_data_analysis_gui.decoders.velocity_kf import kf_fit

    valid = sequences[1:] == sequences[:-1]
    transitions = np.ones((2, 2))
    np.add.at(transitions, (states_[:-1][valid], states_[1:][valid]), 1)
    transitions /= transitions.sum(axis=1, keepdims=True)
    z = features[:, :5]
    mu, precision, logdet = [], [], []
    for state in (0, 1):
        samples = z[states_ == state]
        if len(samples) <= z.shape[1]:
            raise ValueError(f'Insufficient labeled training bins for state {state}')
        cov = np.cov(samples.T) + np.eye(z.shape[1]) * 1e-5
        mu.append(samples.mean(0))
        precision.append(np.linalg.inv(cov))
        logdet.append(np.linalg.slogdet(cov)[1])
    scale = float(np.sqrt(np.mean(np.sum(velocities ** 2, axis=1)))) or 1.0
    velocity_model = kf_fit(features, velocities / scale, sequences)
    return transitions, np.array(mu), np.array(precision), np.array(logdet), scale, velocity_model


def posterior(emission, transition, sequences):
    result = np.empty(len(emission))
    probability = 0.
    for i, (move, stop) in enumerate(emission):
        if i == 0 or sequences[i] != sequences[i - 1]:
            probability = 0.
        prior = transition[0, 1] + probability * (transition[1, 1] - transition[0, 1])
        numerator = prior * stop
        probability = numerator / (numerator + (1 - prior) * move)
        result[i] = probability
    return result


def selection(scores, sequences, start, end):
    above = scores[start:end] > 0.8
    hits = np.flatnonzero(above[1:] & above[:-1] & (sequences[start + 1:end] == sequences[start:end - 1]))
    return start + int(hits[0]) + 1 if hits.size else None


def simulate(data, scores, sequences, decoded):
    starts = np.r_[0, np.flatnonzero(np.diff(data['trial'])) + 1]
    ends = np.r_[starts[1:], len(scores)]
    result = []
    for first, end in zip(starts, ends):
        click = selection(scores, sequences, first, end)
        steps = decoded[first:end].copy()
        steps[0] = 0
        displacement = np.cumsum(steps * BIN, axis=0)
        # Initial position is observed. No subsequent recorded positions drive the cursor.
        simulated = data['xy'][first] + displacement
        last = end - 1 if click is None else click
        result.append((first, click, simulated[last - first], float(data['time'][last])))
    return result


def score_run(data, row, fold, scores, sequences, decoded, grid):
    labels = states(data, grid).astype(bool)
    positive = scores > 0.8
    records = []
    for method, velocity in (('recorded_cursor', np.zeros_like(decoded)), ('decoded_cursor', decoded)):
        for first, click, simulated, time in simulate(data, scores, sequences, velocity):
            result = 'no_click'
            if click is not None:
                result = 'unscored_click'
                if grid is not None:
                    _, half, low, high = grid
                    position = data['xy'][click] if method == 'recorded_cursor' else simulated
                    if (position < low - half).any() or (position > high + half).any():
                        result = 'outside_grid'
                    elif (np.abs(position - data['goal'][click]) <= half).all():
                        result = 'correct'
                    else:
                        result = 'wrong_cell'
            records.append(dict(fold=fold, path=row['path'], date=row['date'], task=row['task'],
                                online=row['online'], method=method, trial=int(data['trial'][first]),
                                result=result, false_stop_click=int(click is not None and not labels[click]),
                                time_s=(float(data['end'][first]) if click is None else time),
                                targets=grid[0] if grid else None))
    return dict(fold=fold, path=row['path'], date=row['date'], task=row['task'], online=row['online'],
                negative=int((~labels).sum()), positive=int(labels.sum()),
                fp=int((positive & ~labels).sum()), tp=int((positive & labels).sum())), records


def write_csv(path, rows):
    import csv

    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(bins, trials):
    groups = []
    for fold in [0, *sorted({r['fold'] for r in bins})]:
        for task in ('all', 'grid', 'centerout'):
            subset = [r for r in bins if (not fold or r['fold'] == fold) and (task == 'all' or r['task'] == task)]
            neg, pos, fp, tp = (sum(r[key] for r in subset) for key in ('negative', 'positive', 'fp', 'tp'))
            for method in ('recorded_cursor', 'decoded_cursor'):
                selected = [r for r in trials if r['method'] == method and (not fold or r['fold'] == fold)
                            and (task == 'all' or r['task'] == task)]
                grid = [r for r in selected if r['targets'] is not None]
                correct = sum(r['result'] == 'correct' for r in grid)
                wrong = sum(r['result'] == 'wrong_cell' for r in grid)
                outside = sum(r['result'] == 'outside_grid' for r in grid)
                clicks = sum(r['result'] != 'no_click' for r in selected)
                false_stop = sum(r['false_stop_click'] for r in selected)
                seconds = sum(r['time_s'] + INTER_TRIAL_S for r in grid)
                net_bits = sum((int(r['result'] == 'correct') - int(r['result'] == 'wrong_cell'))
                               * np.log2(r['targets'] - 1) for r in grid)
                gross_bits = sum(np.log2(r['targets']) for r in grid if r['result'] == 'correct')
                groups.append(dict(fold=fold, task=task, method=method, negative_bins=neg, positive_bins=pos,
                                   fp_bins=fp, tp_bins=tp, bin_fpr=fp / neg if neg else None,
                                   bin_tpr=tp / pos if pos else None, trials=len(selected), clicks=clicks,
                                   false_stop_clicks=false_stop,
                                   false_stop_per_click=false_stop / clicks if clicks else None,
                                   scored_grid_trials=len(grid), correct=correct, wrong_cell=wrong,
                                   outside_grid=outside, no_click=sum(r['result'] == 'no_click' for r in selected),
                                   grid_fp_per_click=(wrong + outside) / (correct + wrong + outside)
                                   if correct + wrong + outside else None, grid_seconds=seconds,
                                   kao_bps=max(0, net_bits) / seconds if seconds else None,
                                   gross_bps=gross_bits / seconds if seconds else None))
    return groups


def cross_validate(output, rows):
    from bci_data_analysis_gui.decoders.velocity_kf import kf_predict

    rows = [r for r in rows if not r['reason']]
    dates = sorted({r['date'] for r in rows})
    if len(dates) < 5:
        raise ValueError('Five folds require five independent recording dates')
    day_fold = {str(day): fold for fold, days in enumerate(np.array_split(dates, 5), 1) for day in days}
    common = None
    for row in rows:
        with np.load(output / 'cache' / (row['cache'] + '.npz')) as cached:
            observed = cached['ids']
            common = observed if common is None else np.intersect1d(common, observed)
    ids = common
    if len(ids) < 5:
        raise ValueError('Fewer than five electrode IDs present in all recordings')
    print(f'{len(ids)} common electrode IDs across {len(rows)} recordings', flush=True)
    moments = {}
    for row in rows:
        data = load_cache(output, row, ids)
        fold = day_fold[row['date']]
        count, total, square = moments.get(fold, (0, 0, 0))
        x = data['x']
        moments[fold] = count + len(x), total + x.sum(0, dtype=np.float64), square + (x.T @ x).astype(float)
    bins, trials = [], []
    for fold in range(1, 6):
        n, sums, squares = (sum(moments[k][i] for k in moments if k != fold) for i in range(3))
        mean = sums / n
        _, eigenvectors = np.linalg.eigh(squares / n - np.outer(mean, mean))
        projection = eigenvectors[:, -20:][:, ::-1].astype(np.float32)
        mean = mean.astype(np.float32)
        train_x, train_y, train_v, train_seq = [], [], [], []
        seq_offset = 0
        for row in rows:
            if day_fold[row['date']] == fold:
                continue
            data = load_cache(output, row, ids)
            train_x.append(data['x'] @ projection - mean @ projection)
            train_y.append(states(data, geometry(data, row)))
            train_v.append(data['velocity'])
            seq = sequence(data) + seq_offset
            train_seq.append(seq)
            seq_offset = seq[-1]
        trans, mu, precision, logdet, scale, kf = fit_projected(
            *map(np.concatenate, (train_x, train_y, train_v, train_seq)))
        np.savez(output / f'fold_{fold}_model.npz', ids=ids, mean=mean, projection=projection,
                 transition=trans, state_mean=mu, precision=precision, logdet=logdet, velocity_scale=scale,
                 **kf)
        for row in rows:
            if day_fold[row['date']] != fold:
                continue
            data = load_cache(output, row, ids)
            z = data['x'] @ projection - mean @ projection
            delta = z[:, None, :5] - mu
            logp = -0.5 * (np.einsum('nsi,sij,nsj->ns', delta, precision, delta) + logdet)
            emissions = np.exp(np.maximum(-700, logp - logp.max(axis=1, keepdims=True)))
            seq = sequence(data)
            scores = posterior(emissions, trans, seq)
            decoded = kf_predict(kf, z, seq) * scale
            bin_row, trial_rows = score_run(data, row, fold, scores, seq, decoded, geometry(data, row))
            bins.append(bin_row)
            trials.extend(trial_rows)
        print(f'Fold {fold} completed', flush=True)
    write_csv(output / 'bin_metrics_by_recording.csv', bins)
    write_csv(output / 'trial_replay.csv', trials)
    write_csv(output / 'metrics.csv', summarize(bins, trials))
    (output / 'fold_dates.json').write_text(json.dumps(day_fold, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--fit-only', action='store_true')
    parser.add_argument('--extract-only', action='store_true')
    args = parser.parse_args()
    if args.fit_only:
        inventory = json.loads((args.output / 'inventory.json').read_text(encoding='utf8'))
    else:
        inventory = prepare(args.root, args.output, args.workers)
    if not args.extract_only:
        cross_validate(args.output, inventory)
