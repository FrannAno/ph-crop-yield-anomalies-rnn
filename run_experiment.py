#!/usr/bin/env python3
"""
run_experiment.py
RNN experiment: predict standardized yield anomalies of palay and corn in 78 Philippine provinces from
year sequences of weather and past anomalies, then flag anomalies from the RNN's residuals.

    python run_experiment.py --data agriclimate_ml_ready.csv --out results/ [--quick]

Steps
 1. Targets and sequences (prepare_data.py): causal 10-year trend baseline, standardized anomaly z.
    Train on target years 1993-2014, choose settings on 2015-2019, test on 2020-2025.
 2. Baselines: trend only (z = 0), last year's anomaly, ridge on current-year weather, and ridge and
    gradient boosting on the same window of years the RNN sees.
 3. RNN (GRU or LSTM, rnn_numpy.py) for three input sets: weather + anomaly history (main), weather only,
    anomaly history only. Cell type, hidden size, weight decay and window length are chosen on 2015-2019;
    the chosen setting is trained with 10 seeds and the seeds are averaged.
 4. Anomaly detection: a test year is flagged when |residual - mean| > k * sd, with mean and sd taken from
    the 2015-2019 residuals (k = 2; 2.5 and 3 also reported).
 5. Detection check with synthetic shocks: yields of random test province-years are cut by 15/25/40%.
 6. Permutation importance of each input variable and each year of the window.
 7. Sensitivity: the main RNN without the rainfall input (2017+ rainfall is a provisional correction).
"""
import argparse
import itertools
import json
import os
import platform
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))     # the two helper modules sit next to this script

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score

import prepare_data as P
import rnn_numpy as R

CLIM_IDX = list(range(7))                     # order of P.CLIMATE
ZLAG, ZKNOWN, CORN = 7, 8, 9
INPUT_SETS = {
    'weather + anomaly history': CLIM_IDX + [ZLAG, ZKNOWN, CORN],
    'weather only': CLIM_IDX + [CORN],
    'anomaly history only': [ZLAG, ZKNOWN, CORN],
}
MAIN = 'weather + anomaly history'
NO_RAIN = [i for i in INPUT_SETS[MAIN] if i != P.CLIMATE.index('precipitation_mm')]
GROUPS = {c: [i] for i, c in enumerate(P.CLIMATE)}
GROUPS.update({'anomaly history': [ZLAG, ZKNOWN], 'crop': [CORN]})
WINDOWS = [3, 5]
LR = 1e-3
DATA = {}                                      # L -> (X, y, meta); filled before worker processes fork


# ------------------------------------------------------------------------------------------------- metrics
def metrics(z, p, meta):
    e = z - p
    yield_obs = meta['yield_t_ha'].to_numpy()
    yield_hat = np.exp(meta['baseline'].to_numpy() + p * meta['anom_scale'].to_numpy())
    return {
        'n': len(z),
        'RMSE': float(np.sqrt(np.mean(e ** 2))),
        'MAE': float(np.mean(np.abs(e))),
        'R2': float(1 - np.mean(e ** 2) / np.var(z)),
        'r': float(np.corrcoef(z, p)[0, 1]) if np.std(p) > 1e-12 else np.nan,
        'RMSE_yield_t_ha': float(np.sqrt(np.mean((yield_obs - yield_hat) ** 2))),
        'MAPE_yield_pct': float(np.mean(np.abs(yield_obs - yield_hat) / yield_obs) * 100),
    }


def cluster_bootstrap(z, preds, clusters, ref='trend only (z = 0)', n_boot=1000, seed=0):
    """95% intervals for R2 of each model and for its MSE gain over `ref`, resampling whole series."""
    rng = np.random.default_rng(seed)
    ids = np.unique(clusters)
    rows_of = {c: np.flatnonzero(clusters == c) for c in ids}
    out = {k: [] for k in preds}
    gain = {k: [] for k in preds}
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[c] for c in rng.choice(ids, size=len(ids), replace=True)])
        zz = z[idx]
        mse_ref = np.mean((zz - preds[ref][idx]) ** 2)
        for k, p in preds.items():
            mse = np.mean((zz - p[idx]) ** 2)
            out[k].append(1 - mse / np.var(zz))
            gain[k].append(1 - mse / mse_ref)
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return {k: q(v) for k, v in out.items()}, {k: q(v) for k, v in gain.items()}


# ------------------------------------------------------------------------------------------------ helpers
def split_masks(meta):
    s = meta['split'].to_numpy()
    return s == 'train', s == 'valid', s == 'test'


def flat(X, cols):
    return X[:, :, cols].reshape(len(X), -1)


def fit_ridge(L, cols, current_only=False):
    X, y, meta = DATA[L]
    tr, va, _ = split_masks(meta)
    F = np.c_[X[:, -1, cols]] if current_only else flat(X, cols)
    best = None
    for a in [0.01, 0.1, 1, 10, 100, 1000, 10000]:
        mse = float(np.mean((Ridge(alpha=a).fit(F[tr], y[tr]).predict(F[va]) - y[va]) ** 2))
        if best is None or mse < best[0]:
            best = (mse, a)
    model = Ridge(alpha=best[1]).fit(F[tr], y[tr])
    return model, best


def rnn_job(args):
    kind, H, wd, L, seed, cols = args
    X, y, meta = DATA[L]
    tr, va, _ = split_masks(meta)
    t0 = time.time()
    m = R.train(kind, H, X[tr][:, :, cols], y[tr], X[va][:, :, cols], y[va], seed=seed, lr=LR,
                weight_decay=wd, patience=60, max_epochs=400)
    return {'cell': kind, 'hidden': H, 'weight_decay': wd, 'window': L, 'seed': seed,
            'val_mse': m.best_val_mse, 'best_epoch': m.best_epoch, 'seconds': time.time() - t0}


def train_final(cfg, cols, seeds):
    X, y, meta = DATA[cfg['window']]
    tr, va, _ = split_masks(meta)
    return [R.train(cfg['cell'], cfg['hidden'], X[tr][:, :, cols], y[tr], X[va][:, :, cols], y[va], seed=s,
                    lr=LR, weight_decay=cfg['weight_decay'], patience=60, max_epochs=400) for s in seeds]


def final_job(args):
    cfg, cols, seed = args
    return train_final(cfg, cols, [seed])[0]


def ens_predict(models, X, cols):
    return np.mean([R.predict(m, X[:, :, cols]) for m in models], axis=0)


# ---------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default='results')
    ap.add_argument('--quick', action='store_true', help='tiny grid and few seeds, for testing the pipeline')
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()
    raw = pd.read_csv(args.data)

    # decoupled weight decay shrinks weights by lr * wd per step: 1e-3 is almost none, 1e-1 is strong
    grid = dict(cell=['GRU', 'LSTM'], hidden=[4, 8, 16], weight_decay=[1e-3, 1e-2, 1e-1], window=WINDOWS)
    search_seeds, final_seeds, synth_reps = [0, 1, 2], list(range(10)), 20
    if args.quick:
        grid = dict(cell=['GRU'], hidden=[8], weight_decay=[1e-3], window=[5])
        search_seeds, final_seeds, synth_reps = [0], [0, 1], 2

    # 1. data -------------------------------------------------------------------------------------------
    for L in sorted(set(grid['window']) | set(WINDOWS)):
        _, X, y, meta = P.prepare_frame(raw, L)
        DATA[L] = (X, y, meta)
    ref_meta = DATA[WINDOWS[0]][2]
    for L in DATA:
        assert DATA[L][2][['province', 'crop', 'year']].equals(ref_meta[['province', 'crop', 'year']]), 'samples differ by window'
    X5, y, meta = DATA[5]
    tr, va, te = split_masks(meta)
    series = (meta['province'] + '|' + meta['crop'] + '|' + meta['segment'].astype(str)).to_numpy()
    area_med = meta.groupby(['province', 'crop'])['harvested_area_ha'].transform('median').to_numpy()
    big = area_med >= 1000
    info = {'samples': {k: int(m.sum()) for k, m in zip(['train', 'valid', 'test'], [tr, va, te])},
            'series': int(len(np.unique(series))), 'target_years': [int(meta['year'].min()), int(meta['year'].max())],
            'test_rows_in_series_with_median_area_ge_1000ha': int((te & big).sum())}
    print('data:', info, flush=True)

    # 2. baselines ---------------------------------------------------------------------------------------
    preds = {}        # name -> predictions for every sample (sample order is identical for every window)
    chosen = {}
    preds['trend only (z = 0)'] = np.zeros(len(y))
    lag1 = X5[:, -2, ZLAG]
    preds["last year's anomaly"] = lag1
    m, best = fit_ridge(5, CLIM_IDX + [CORN], current_only=True)
    preds['ridge: current-year weather'] = m.predict(X5[:, -1, CLIM_IDX + [CORN]])
    chosen['ridge: current-year weather'] = {'alpha': best[1]}
    ridge_models = {}
    for name, cols in INPUT_SETS.items():
        cand = [(fit_ridge(L, cols), L) for L in WINDOWS]
        (mdl, best), L = min(cand, key=lambda c: c[0][1][0])
        X_L = DATA[L][0]
        preds[f'ridge window: {name}'] = mdl.predict(flat(X_L, cols))
        chosen[f'ridge window: {name}'] = {'alpha': best[1], 'window': L}
        ridge_models[name] = (mdl, L)
    best_gbm = None
    for L, d, lr, it in itertools.product(WINDOWS, [2, 3], [0.03, 0.1], [100, 300]):
        XL, _, _ = DATA[L]
        F = flat(XL, INPUT_SETS[MAIN])
        g = HistGradientBoostingRegressor(max_depth=d, learning_rate=lr, max_iter=it, random_state=0).fit(F[tr], y[tr])
        mse = float(np.mean((g.predict(F[va]) - y[va]) ** 2))
        if best_gbm is None or mse < best_gbm[0]:
            best_gbm = (mse, g, L, {'max_depth': d, 'learning_rate': lr, 'max_iter': it, 'window': L})
    preds[f'gradient boosting window: {MAIN}'] = best_gbm[1].predict(flat(DATA[best_gbm[2]][0], INPUT_SETS[MAIN]))
    chosen[f'gradient boosting window: {MAIN}'] = best_gbm[3]
    print('baselines done', round(time.time() - t_start), 's', flush=True)

    # 3. RNN: search, then final seeds --------------------------------------------------------------------
    jobs = []
    for name, cols in INPUT_SETS.items():
        for kind, H, wd, L in itertools.product(grid['cell'], grid['hidden'], grid['weight_decay'], grid['window']):
            for s in search_seeds:
                jobs.append((name, (kind, H, wd, L, s, cols)))
    with Pool(args.workers) as pool:
        res = pool.map(rnn_job, [j[1] for j in jobs])
    hp = pd.DataFrame([{'input_set': n, **r} for (n, _), r in zip(jobs, res)])
    hp.to_csv(os.path.join(args.out, 'hp_search_rnn.csv'), index=False)
    agg = hp.groupby(['input_set', 'cell', 'hidden', 'weight_decay', 'window']).agg(
        val_mse=('val_mse', 'mean'), val_mse_sd=('val_mse', 'std'), epoch=('best_epoch', 'median')).reset_index()
    agg['val_R2'] = 1 - agg['val_mse'] / np.var(y[va])
    agg.sort_values(['input_set', 'val_mse']).to_csv(os.path.join(args.out, 'hp_search_rnn_summary.csv'), index=False)
    print('RNN search done', round(time.time() - t_start), 's', flush=True)

    rnn_models, rnn_cfg = {}, {}
    final_specs = {}
    for name, cols in INPUT_SETS.items():
        b = agg[agg['input_set'] == name].sort_values('val_mse').iloc[0]
        cfg = {'cell': b['cell'], 'hidden': int(b['hidden']), 'weight_decay': float(b['weight_decay']), 'window': int(b['window'])}
        final_specs[name] = (cfg, cols)
    final_specs['main without rainfall'] = (final_specs[MAIN][0], NO_RAIN)
    flat_jobs = [(k, (cfg, cols, s)) for k, (cfg, cols) in final_specs.items() for s in final_seeds]
    with Pool(args.workers) as pool:
        trained = pool.map(final_job, [j[1] for j in flat_jobs])
    per_seed_rows = []
    for k, (cfg, cols) in final_specs.items():
        models = [m for (kk, _), m in zip(flat_jobs, trained) if kk == k]
        rnn_models[k], rnn_cfg[k] = models, cfg
        XL = DATA[cfg['window']][0]
        label = f"RNN ({cfg['cell']}): {k}"
        preds[label] = ens_predict(models, XL, cols)
        chosen[label] = {**cfg, 'seeds': len(models), 'best_epochs': [int(m.best_epoch) for m in models]}
        for s, mdl in zip(final_seeds, models):
            p = R.predict(mdl, XL[:, :, cols])
            per_seed_rows.append({'model': label, 'seed': s, **{f'test_{a}': v for a, v in metrics(y[te], p[te], meta[te]).items()},
                                  'val_R2': 1 - np.mean((p[va] - y[va]) ** 2) / np.var(y[va])})
    pd.DataFrame(per_seed_rows).to_csv(os.path.join(args.out, 'test_metrics_per_seed.csv'), index=False)
    print('final RNNs done', round(time.time() - t_start), 's', flush=True)
    main_label = f"RNN ({rnn_cfg[MAIN]['cell']}): {MAIN}"

    # 4. evaluation tables ----------------------------------------------------------------------------------
    ci_r2, ci_gain = cluster_bootstrap(y[te], {k: p[te] for k, p in preds.items()}, series[te])
    rows = []
    for k, p in preds.items():
        for subset, mask in [('all test rows', te), ('series with median area >= 1,000 ha', te & big)]:
            row = {'model': k, 'subset': subset, **metrics(y[mask], p[mask], meta[mask]),
                   'val_R2': float(1 - np.mean((p[va] - y[va]) ** 2) / np.var(y[va]))}
            if subset == 'all test rows':
                row.update({'R2_ci_low': ci_r2[k][0], 'R2_ci_high': ci_r2[k][1],
                            'gain_vs_trend_only': float(1 - np.mean((y[te] - p[te]) ** 2) / np.mean(y[te] ** 2)),
                            'gain_ci_low': ci_gain[k][0], 'gain_ci_high': ci_gain[k][1]})
            rows.append(row)
    tm = pd.DataFrame(rows)
    tm.to_csv(os.path.join(args.out, 'test_metrics.csv'), index=False)
    out_pred = meta[['province', 'crop', 'segment', 'year', 'split', 'yield_t_ha', 'baseline', 'anom_scale',
                     'harvested_area_ha']].copy()
    out_pred['z_observed'] = y
    for k, p in preds.items():
        out_pred[k] = p
    out_pred.to_csv(os.path.join(args.out, 'predictions.csv'), index=False)

    # 5. anomaly detection on the test years ----------------------------------------------------------------
    def residual_scores(z, p, ref_mask):
        e = z - p
        mu, sd = float(np.mean(e[ref_mask])), float(np.std(e[ref_mask]))
        return (e - mu) / sd, mu, sd

    det_models = {main_label: preds[main_label], f'ridge window: {MAIN}': preds[f'ridge window: {MAIN}'],
                  'no model (trend deviation only)': np.zeros(len(y))}
    flags = []
    thresholds = {}
    for name, p in det_models.items():
        sc, mu, sd = residual_scores(y, p, va)
        thresholds[name] = {'mean': mu, 'sd': sd}
        for k in [2.0, 2.5, 3.0]:
            thresholds[name][f'n_flagged_test_k{k}'] = int((np.abs(sc[te]) > k).sum())
        if name == main_label:
            main_scores = sc
    fl = meta[te].copy()
    fl['z_observed'] = y[te]
    fl['z_expected_rnn'] = preds[main_label][te]
    fl['score'] = main_scores[te]
    fl['yield_trend_expected'] = np.exp(fl['baseline'])
    fl['yield_rnn_expected'] = np.exp(fl['baseline'] + fl['z_expected_rnn'] * fl['anom_scale'])
    fl = fl[np.abs(fl['score']) > 2.0].sort_values('score')
    fl['direction'] = np.where(fl['score'] < 0, 'below expectation', 'above expectation')
    fl[['province', 'crop', 'year', 'direction', 'yield_t_ha', 'yield_trend_expected', 'yield_rnn_expected',
        'z_observed', 'z_expected_rnn', 'score', 'harvested_area_ha']].round(4).to_csv(
        os.path.join(args.out, 'anomalies_flagged_test.csv'), index=False)

    # 6. synthetic shocks ----------------------------------------------------------------------------------
    rng = np.random.default_rng(123)
    main_cfg, main_cols = rnn_cfg[MAIN], INPUT_SETS[MAIN]
    rmodel, rL = ridge_models[MAIN]
    labelled_test = raw.index[(raw['label_status'] == 'ok') & raw['year'].between(*P.SPLITS['test'])].to_numpy()
    synth = []
    for delta in [0.15, 0.25, 0.40]:
        for rep in range(synth_reps):
            pick = rng.choice(labelled_test, size=int(round(0.05 * len(labelled_test))), replace=False)
            mod = raw.copy()
            mod.loc[pick, 'yield_t_ha'] = mod.loc[pick, 'yield_t_ha'] * (1 - delta)
            mod.loc[pick, 'production_tonnes'] = mod.loc[pick, 'production_tonnes'] * (1 - delta)
            shocked = set(zip(mod.loc[pick, 'province'], mod.loc[pick, 'crop'], mod.loc[pick, 'year']))
            dets = {}
            for L in sorted({main_cfg['window'], rL}):
                _, Xs, ys, ms = P.prepare_frame(mod, L)
                dets[L] = (Xs, ys, ms)
            Xm, ys, ms = dets[main_cfg['window']]
            trs, vas, tes = split_masks(ms)
            lab = np.array([(a, b, c) in shocked for a, b, c in zip(ms['province'], ms['crop'], ms['year'])])
            p_main = ens_predict(rnn_models[MAIN], Xm, main_cols)
            p_ridge = rmodel.predict(flat(dets[rL][0], INPUT_SETS[MAIN]))
            for name, p in [(main_label, p_main), (f'ridge window: {MAIN}', p_ridge), ('no model (trend deviation only)', np.zeros(len(ys)))]:
                sc = ((ys - p) - thresholds[name]['mean']) / thresholds[name]['sd']
                s_te, l_te = np.abs(sc[tes]), lab[tes]
                flag = s_te > 2.0
                tp = int((flag & l_te).sum())
                prec = tp / max(1, int(flag.sum()))
                rec = tp / max(1, int(l_te.sum()))
                synth.append({'shock': delta, 'rep': rep, 'detector': name, 'n_shocked': int(l_te.sum()),
                              'n_flagged': int(flag.sum()), 'precision': prec, 'recall': rec,
                              'F1': 0 if prec + rec == 0 else 2 * prec * rec / (prec + rec),
                              'AUC_PR': float(average_precision_score(l_te, s_te)),
                              'base_rate': float(l_te.mean())})
    sy = pd.DataFrame(synth)
    sy.to_csv(os.path.join(args.out, 'synthetic_detection_runs.csv'), index=False)
    sy.groupby(['shock', 'detector'])[['precision', 'recall', 'F1', 'AUC_PR', 'base_rate']].agg(['mean', 'std']).round(4).to_csv(
        os.path.join(args.out, 'synthetic_detection_summary.csv'))
    print('synthetic evaluation done', round(time.time() - t_start), 's', flush=True)

    # 7. permutation importance (main RNN, test rows) ---------------------------------------------------------
    XL = DATA[main_cfg['window']][0]
    Xte = XL[te][:, :, :]
    base_mse = float(np.mean((ens_predict(rnn_models[MAIN], Xte, main_cols) - y[te]) ** 2))
    prng = np.random.default_rng(7)
    imp = []
    for gname, gcols in GROUPS.items():
        vals = []
        for _ in range(10):
            Xp = Xte.copy()
            perm = prng.permutation(len(Xp))
            Xp[:, :, gcols] = Xp[perm][:, :, gcols]
            vals.append(np.mean((ens_predict(rnn_models[MAIN], Xp, main_cols) - y[te]) ** 2) / base_mse - 1)
        imp.append({'kind': 'variable', 'name': gname, 'mse_increase_pct': 100 * float(np.mean(vals)),
                    'sd_pct': 100 * float(np.std(vals))})
    T = Xte.shape[1]
    for j in range(T):
        vals = []
        for _ in range(10):
            Xp = Xte.copy()
            perm = prng.permutation(len(Xp))
            Xp[:, j, :] = Xp[perm][:, j, :]
            vals.append(np.mean((ens_predict(rnn_models[MAIN], Xp, main_cols) - y[te]) ** 2) / base_mse - 1)
        lag = T - 1 - j
        imp.append({'kind': 'year in window', 'name': 'year t (current)' if lag == 0 else f'year t-{lag}',
                    'mse_increase_pct': 100 * float(np.mean(vals)), 'sd_pct': 100 * float(np.std(vals))})
    pd.DataFrame(imp).to_csv(os.path.join(args.out, 'permutation_importance.csv'), index=False)

    # 8. run info ---------------------------------------------------------------------------------------
    info.update({'chosen_settings': chosen, 'detection_thresholds': thresholds, 'main_model': main_label,
                 'seconds': round(time.time() - t_start), 'quick': args.quick,
                 'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                              'scikit-learn': sklearn.__version__}})
    with open(os.path.join(args.out, 'run_info.json'), 'w') as f:
        json.dump(info, f, indent=2, default=str)
    show = tm[tm['subset'] == 'all test rows'][['model', 'val_R2', 'R2', 'R2_ci_low', 'R2_ci_high', 'RMSE', 'MAE', 'r', 'RMSE_yield_t_ha']]
    print(show.round(3).to_string(index=False))
    print('done in', round(time.time() - t_start), 's')


if __name__ == '__main__':
    main()
