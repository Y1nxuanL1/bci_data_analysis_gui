"""Five-fold within-day Grid HMM with equal move/stop samples per trial."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

from kao_hmm_cv import posterior, write_csv
from kao_hmm_dwell_windows import DWELL, WINDOWS, evaluate, rates, stop_labels
from kao_hmm_joystick import cached, starts_ends

CLICK_THRESHOLD = .5


def midpoint_samples(time, indices, center, count):
    order = np.argsort(np.abs(time[indices] - center), kind='stable')
    return np.sort(indices[order[:count]])


def pairs(data, width):
    time, period = data['time'], float(data['period'])
    stop = stop_labels(data, width)
    result = []
    for start, end in starts_ends(data['trial']):
        trial = data['trial'][start]
        if not data['success'][trial]:
            continue
        dwell_start = data['trial_end'][trial] - DWELL
        move_center = dwell_start / 2
        idx = np.arange(start, end)
        move = idx[(time[idx] < dwell_start) & (np.abs(time[idx] - move_center) <= width / 2)]
        hold = idx[stop[idx]]
        count = min(len(move), len(hold), round(width / period))
        if count < max(2, int(width / period) - 1):
            continue
        move = midpoint_samples(time, move, move_center, count)
        hold = midpoint_samples(time, hold, data['trial_end'][trial] - DWELL / 2, count)
        if np.any(np.diff(data['seq'][move])) or np.any(np.diff(data['seq'][hold])):
            continue
        result.append((int(trial), move, hold))
    return result


def fit(local, samples, fold, width, ids):
    train = {i for i in range(5) if i not in (fold, (fold+1)%5)}
    move, hold = [], []
    transitions = np.ones((2, 2))
    for data, folds, selected in zip(local, samples[0], samples[1]):
        accepted = []
        for trial, m, h in selected:
            if folds[trial] in train:
                accepted.append(trial)
                move.append(data['x'][m])
                hold.append(data['x'][h])
        # Estimate transitions on uninterrupted chronological sequences of paired training trials.
        y = stop_labels(data, width).astype(np.intp)
        keep = (data['seq'][1:] == data['seq'][:-1]) & np.isin(data['trial'][1:], accepted)
        np.add.at(transitions, (y[:-1][keep], y[1:][keep]), 1)
    a, b = np.concatenate(move), np.concatenate(hold)
    assert len(a) == len(b)
    x = np.concatenate((a,b)).astype(np.float32)
    mean = x.mean(0)
    x -= mean
    _, axes = eigh(x.T @ x / len(x), subset_by_index=(len(ids)-5,len(ids)-1))
    groups = np.split(x @ axes, 2)
    mu = np.stack([g.mean(0) for g in groups])
    cov = np.stack([np.cov(g.T) for g in groups]) + 1e-5*np.eye(5)
    transitions /= transitions.sum(1, keepdims=True)
    return mean, axes, dict(transition=transitions, mu=mu, precision=np.linalg.inv(cov),
                            logdet=np.linalg.slogdet(cov)[1], n_move=len(a), n_stop=len(b),
                            n_paired_trials=len(move))


def balanced_counts(data, pairs_, folds, wanted, mean, axes, model):
    counts = Counter(neg=0, pos=0, fp=0, fn=0, trials=0)
    z = (data['x'].astype(np.float32) - mean) @ axes
    diff = z[:, None, :] - model['mu']
    logp = -.5 * (np.einsum('nsi,sij,nsj->ns', diff, model['precision'], diff) + model['logdet'])
    e = np.exp(np.maximum(-700, logp - logp.max(1, keepdims=True)))
    # Replay each trial in order before scoring only its balanced reference windows.
    state = posterior(e, model['transition'], data['seq']) > CLICK_THRESHOLD
    for trial, move, hold in pairs_:
        if folds[trial] == wanted:
            counts.update(neg=len(move), pos=len(hold), fp=int(state[move].sum()),
                          fn=int((~state[hold]).sum()), trials=1)
    return counts


def diagnostic_counts(r):
    r.update(fpr=r['fp']/r['neg'] if r['neg'] else None,
             fnr=r['fn']/r['pos'] if r['pos'] else None)
    return r


def run(cache, previous, output, date=None):
    output.mkdir(parents=True,exist_ok=True)
    cohort={r['path']:r for r in json.loads((cache/'cohort.json').read_text(encoding='utf8'))}
    if date:
        day_rows = [r for r in cohort.values() if r['date'] == date and not r['reason'] and r.get('trials')]
        train = [r for r in day_rows if r['mode']=='joystick' and r['dwell_s']==DWELL
                 and (r['behavioral_trials'] or r['trials']) > 50]
        test = [r for r in day_rows if r['mode']=='bci' and r['dwell_s'] >= .1]
        if not train or not test:
            raise ValueError(f'{date}: no eligible training or test XDFs')
        configs = [dict(test_day=date, training=[r['path'] for r in train], testing=[r['path'] for r in test])]
    else:
        configs=[r for r in json.loads((previous/'pairings.json').read_text()) if r['mode']=='same_day']
    diagnostics, online, assignments = [], [], []
    for cfg in configs:
        day = cfg['test_day']
        if date:
            common = None
            for path in cfg['training'] + cfg['testing']:
                row = cohort[path]
                with np.load(cache/'cache'/(row['cache']+'.npz')) as p:
                    common = p['ids'] if common is None else np.intersect1d(common, p['ids'])
            ids = common
            if len(ids) < 5:
                raise ValueError(f'{day}: fewer than five shared electrode IDs')
        else:
            with np.load(previous/f'{day}_same_day_100ms.npz') as p:
                ids=p['ids']
        print(day, len(ids), 'shared electrodes', flush=True)
        sources=[cohort[p] for p in cfg['training']]
        testing=[cohort[p] for p in cfg['testing']]
        local=[cached(cache,r,ids) for r in sources]
        test_data=[cached(cache,r,ids) for r in testing]
        folds=[]
        for source,data in zip(sources,local):
            membership=np.empty(len(data['trial_id']),int)
            for i,indices in enumerate(np.array_split(np.arange(len(membership)),5)):
                membership[indices]=i
                assignments.extend(dict(date=day,path=source['path'],trial=int(data['trial_id'][t]),
                                        trial_index=int(t),fold=i+1) for t in indices)
            folds.append(membership)
        for width in WINDOWS:
            ms=round(width*1000)
            windows=[pairs(data,width) for data in local]
            print(day,ms,'eligible pairs',sum(map(len,windows)),flush=True)
            for fold in range(5):
                val=(fold+1)%5
                mean,axes,model=fit(local,(folds,windows),fold,width,ids)
                np.savez(output/f'{day}_balanced_{ms}ms_fold{fold+1}.npz',ids=ids,mean=mean,axes=axes,**model)
                for split,target in (('validation',val),('offline_test',fold)):
                    total=Counter()
                    for data,selected,membership in zip(local,windows,folds):
                        total.update(balanced_counts(data,selected,membership,target,mean,axes,model))
                    diagnostics.append(diagnostic_counts(dict(date=day,stop_ms=ms,fold=fold+1,split=split,
                        train_paired_trials=model['n_paired_trials'],train_move=model['n_move'],
                        train_stop=model['n_stop'],**total)))
                for row,data in zip(testing,test_data):
                    online.append(rates(dict(date=day,stop_ms=ms,fold=fold+1,path=row['path'],
                                             **evaluate(data,row,width,mean,axes,model,threshold=CLICK_THRESHOLD,hold_s=0,
                                                        reference_dwell=row.get('dwell_s', DWELL)))))
    write_csv(output/'fold_assignments.csv',assignments)
    write_csv(output/'offline_fold_metrics.csv',diagnostics)
    def export_online(row):
        if not date:
            return row
        return {k.replace('_200ms', '_ref'): v for k, v in row.items()}

    write_csv(output/'online_by_xdf_and_fold.csv', [
        dict(export_online(r), reference_dwell_ms=round(cohort[r['path']]['dwell_s']*1000)) if date
        else r for r in online])
    groups=defaultdict(Counter)
    for row in diagnostics:
        groups[row['date'],row['stop_ms'],row['split']].update(
            {k:row[k] for k in ('neg','pos','fp','fn','trials')})
    write_csv(output/'offline_summary.csv',[diagnostic_counts(dict(date=d,stop_ms=m,split=s,**c))
                                            for (d,m,s),c in sorted(groups.items())])
    grouped=defaultdict(Counter)
    for row in online:
        grouped[row['date'],row['stop_ms'],row['fold']].update(
            {k:v for k,v in row.items() if type(v) is int and k not in ('stop_ms','fold')})
    write_csv(output/'online_by_fold.csv',[export_online(rates(dict(date=d,stop_ms=m,fold=f,**c)))
                                          for (d,m,f),c in sorted(grouped.items())])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cache','previous','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--date')
    args=parser.parse_args()
    run(args.cache,args.previous,args.output,args.date)
