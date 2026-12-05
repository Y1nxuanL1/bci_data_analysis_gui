"""Compare centered stop-label windows for 200 ms Grid dwell recordings."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from kao_hmm_cv import posterior, write_csv
from kao_hmm_joystick import cached, first_clicks, geometry_for

DAYS = ('2026-11-11', '2026-11-20', '2026-11-23')
WINDOWS = (.100, .150, .200)
DWELL = .200


def stop_labels(data, width, dwell=DWELL):
    trial = data['trial']
    remaining = data['trial_end'][trial] - data['time']
    margin = (dwell - width) / 2
    return data['success'][trial] & (remaining >= margin) & (remaining <= dwell - margin)


def fit(output, sources, ids):
    data = [cached(output, source, ids) for source in sources]
    x = np.concatenate([d['x'] for d in data]).astype(np.float32)
    mean = x.mean(0)
    x -= mean
    _, axes = eigh(x.T @ x / len(x), subset_by_index=(len(ids) - 5, len(ids) - 1))
    z = x @ axes
    adjacent = np.r_[False, np.concatenate([
        np.r_[np.diff(d['seq']) == 0, False] for d in data])[:-1]]
    models = []
    for width in WINDOWS:
        y = np.concatenate([stop_labels(d, width) for d in data]).astype(np.intp)
        transition = np.ones((2, 2))
        idx = np.flatnonzero(adjacent)
        np.add.at(transition, (y[idx-1], y[idx]), 1)
        transition /= transition.sum(axis=1, keepdims=True)
        groups = [z[y == c] for c in range(2)]
        mu = np.array([g.mean(0) for g in groups])
        cov = np.array([np.cov(g.T) for g in groups])
        cov += 1e-5 * np.eye(z.shape[1])
        models.append(dict(transition=transition, mu=mu, precision=np.linalg.inv(cov),
                           logdet=np.linalg.slogdet(cov)[1], n_stop=int(y.sum())))
    return mean, axes, models


def evaluate(data, row, width, mean, axes, model, threshold=.8, hold_s=.04, reference_dwell=DWELL):
    z = (data['x'].astype(np.float32) - mean) @ axes
    delta = z[:, None, :] - model['mu']
    logp = -.5 * (np.einsum('nsi,sij,nsj->ns', delta, model['precision'], delta) + model['logdet'])
    emission = np.exp(np.maximum(-700, logp - logp.max(axis=1, keepdims=True)))
    scores = posterior(emission, model['transition'], data['seq'])
    grid, hit = geometry_for(data, row)
    clicks = first_clicks(data, scores, threshold, hold_s, False, grid)
    predicted = scores > threshold
    scored = hit is not None
    clicked = clicks >= 0
    correct = clicked & hit[np.maximum(clicks, 0)] if scored else np.zeros(len(clicks), bool)
    successful = data['success']
    # Use the full 200 ms as a common reference for all three training windows.
    common = stop_labels(data, reference_dwell, reference_dwell)
    own = stop_labels(data, min(width, reference_dwell), reference_dwell)
    metrics = dict(trials=len(clicks), scored_trials=len(clicks) if scored else 0,
                   recorded_successes=int(successful.sum()) if scored else 0,
                   correct_clicks=int(correct.sum()), incorrect_clicks=int((clicked & ~correct).sum()) if scored else 0,
                   missed_successes=int((successful & ~correct).sum()) if scored else 0,
                   no_click=int((~clicked).sum()), unscored_clicks=int(clicked.sum()) if not scored else 0)
    for suffix, labels in (('200ms', common), ('own_window', own)):
        metrics.update({f'neg_{suffix}': int((~labels).sum()), f'pos_{suffix}': int(labels.sum()),
                        f'fp_{suffix}': int((predicted & ~labels).sum()),
                        f'fn_{suffix}': int((~predicted & labels).sum())})
    return metrics


def rates(row):
    def ratio(n, d):
        return n / d if d else None

    fp, tp = row['incorrect_clicks'], row['correct_clicks']
    row.update(fp_per_click=ratio(fp, fp + tp), fp_per_trial=ratio(fp, row['scored_trials']),
               fn_per_recorded_success=ratio(row['missed_successes'], row['recorded_successes']))
    for suffix in ('200ms', 'own_window'):
        for kind, denominator in (('fp', 'neg'), ('fn', 'pos')):
            row[f'{kind}_rate_{suffix}'] = ratio(row[f'{kind}_{suffix}'], row[f'{denominator}_{suffix}'])
    return row


def run(root, cache, output):
    output.mkdir(parents=True, exist_ok=True)
    cohort = json.loads((cache/'cohort.json').read_text(encoding='utf8'))
    rows = []
    for row in cohort:
        if (row['date'] not in DAYS or row['task'] != 'grid' or row['reason'] or
                not row.get('trials') or not row.get('config')):
            continue
        cfg = json.loads((root/row['config']).read_text(encoding='utf-8-sig'))
        if cfg['GENERAL_TIMING']['DWELL_TIME_SEC'] != DWELL:
            continue
        if row['train_eligible'] or row['mode'] == 'bci':
            with np.load(cache/'cache'/(row['cache']+'.npz')) as data:
                row['ids'] = set(data['ids'].tolist())
            rows.append(row)
    trains = [r for r in rows if r['train_eligible']]
    tests = [r for r in rows if r['mode'] == 'bci']
    # Fix the electrode input set across all six comparisons for these dates.
    ids = np.asarray(sorted(set.intersection(*(r['ids'] for r in rows))))
    if len(ids) < 5:
        raise ValueError('At least five shared electrode IDs are required')
    pairing, details = [], []
    for day in DAYS:
        testing = [r for r in tests if r['date'] == day]
        for method in ('same_day', 'leave_day_out'):
            src = [r for r in trains if (r['date'] == day) == (method == 'same_day')]
            mean, axes, models = fit(cache, src, ids)
            print(day, method, len(ids), len(src), len(testing), flush=True)
            pairing.append(dict(test_day=day, mode=method, channels=len(ids),
                                training=[r['path'] for r in src], testing=[r['path'] for r in testing]))
            for width, model in zip(WINDOWS, models):
                ms = round(width*1000)
                np.savez(output/f'{day}_{method}_{ms}ms.npz', ids=ids, mean=mean, axes=axes, **model)
                for row in testing:
                    data = cached(cache, row, ids)
                    details.append(rates(dict(test_day=day, mode=method, stop_ms=ms, xdf=row['path'],
                                              **evaluate(data, row, width, mean, axes, model))))
    (output/'pairings.json').write_text(json.dumps(pairing, indent=2), encoding='utf8')
    write_csv(output/'by_xdf.csv', details)
    from collections import defaultdict, Counter
    aggregate = defaultdict(Counter)
    for row in details:
        for day in (row['test_day'], 'all'):
            key = day, row['mode'], row['stop_ms']
            aggregate[key].update({k:v for k,v in row.items() if type(v) is int and k != 'stop_ms'})
    write_csv(output/'summary.csv', [
        rates(dict(test_day=key[0], mode=key[1], stop_ms=key[2], **values))
        for key, values in sorted(aggregate.items())])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'cache', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.root, args.cache, args.output)
