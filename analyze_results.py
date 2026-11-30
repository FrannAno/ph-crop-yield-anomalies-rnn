#!/usr/bin/env python3
"""
analyze_results.py
Post-hoc analysis of results/ written by run_experiment.py: paired comparisons with confidence intervals,
results by test year, a size breakdown of the flagged anomalies, and the report figures.

    python analyze_results.py --results results/ --figures figures/
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# reference palette (light mode) from the dataviz skill; first three slots validate all-pairs
SURFACE, INK, INK2, MUTED, GRID, AXIS = '#fcfcfb', '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': INK2,
    'text.color': INK, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'grid.linestyle': '-',
    'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10, 'axes.titlesize': 12,
    'axes.titleweight': 'bold', 'legend.frameon': False, 'lines.linewidth': 2,
})


def paired_bootstrap(z, a, b, clusters, n_boot=2000, seed=0):
    """Difference in R2 (a minus b) with a 95% interval, resampling whole province-crop series."""
    rng = np.random.default_rng(seed)
    ids = np.unique(clusters)
    rows_of = {c: np.flatnonzero(clusters == c) for c in ids}
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[c] for c in rng.choice(ids, size=len(ids), replace=True)])
        v = np.var(z[idx])
        diffs.append((np.mean((z[idx] - b[idx]) ** 2) - np.mean((z[idx] - a[idx]) ** 2)) / v)
    point = (np.mean((z - b) ** 2) - np.mean((z - a) ** 2)) / np.var(z)
    return point, np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), float(np.mean(np.array(diffs) > 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--figures', default='figures')
    args = ap.parse_args()
    os.makedirs(args.figures, exist_ok=True)
    R = args.results
    pred = pd.read_csv(os.path.join(R, 'predictions.csv'))
    tm = pd.read_csv(os.path.join(R, 'test_metrics.csv'))
    info = json.load(open(os.path.join(R, 'run_info.json')))
    te = pred[pred['split'] == 'test'].reset_index(drop=True)
    z = te['z_observed'].to_numpy()
    clusters = (te['province'] + '|' + te['crop'] + '|' + te['segment'].astype(str)).to_numpy()
    names = [c for c in tm['model'].unique()]
    rnn = {n.split(': ', 1)[1]: n for n in names if n.startswith('RNN')}
    main_rnn = rnn['weather + anomaly history']

    # 1. paired comparisons ----------------------------------------------------------------------------------
    pairs = [
        ('Does weather add to anomaly history? (RNN)', main_rnn, rnn['anomaly history only']),
        ('Does weather add to anomaly history? (ridge)', 'ridge window: weather + anomaly history', 'ridge window: anomaly history only'),
        ('Does weather alone beat the trend? (RNN)', rnn['weather only'], 'trend only (z = 0)'),
        ('Does weather alone beat the trend? (ridge)', 'ridge window: weather only', 'trend only (z = 0)'),
        ('RNN vs ridge, same inputs (weather + history)', main_rnn, 'ridge window: weather + anomaly history'),
        ('RNN vs ridge, same inputs (history only)', rnn['anomaly history only'], 'ridge window: anomaly history only'),
        ('RNN vs gradient boosting, same inputs', main_rnn, 'gradient boosting window: weather + anomaly history'),
        ('Main RNN with vs without rainfall', main_rnn, rnn['main without rainfall']),
    ]
    rows = []
    for q, a, b in pairs:
        d, lo, hi, share = paired_bootstrap(z, te[a].to_numpy(), te[b].to_numpy(), clusters)
        rows.append({'question': q, 'model_a': a, 'model_b': b, 'R2_a_minus_b': d, 'ci_low': lo, 'ci_high': hi,
                     'share_of_resamples_a_better': share})
    pc = pd.DataFrame(rows)
    pc.to_csv(os.path.join(R, 'paired_comparisons.csv'), index=False)
    print(pc.round(3).to_string(index=False))

    # 2. by test year ---------------------------------------------------------------------------------------
    by_year = []
    for y, g in te.groupby('year'):
        zz = g['z_observed'].to_numpy()
        row = {'year': int(y), 'n': len(g), 'mean_observed_z': float(zz.mean())}
        for n in ['ridge window: anomaly history only', rnn['anomaly history only'], main_rnn, rnn['weather only']]:
            row[f'R2 | {n}'] = float(1 - np.mean((zz - g[n].to_numpy()) ** 2) / np.var(zz))
        by_year.append(row)
    by = pd.DataFrame(by_year)
    by.to_csv(os.path.join(R, 'test_metrics_by_year.csv'), index=False)
    print(by.round(3).to_string(index=False))

    # 3. flagged anomalies by series size ----------------------------------------------------------------------
    fl = pd.read_csv(os.path.join(R, 'anomalies_flagged_test.csv'))
    fl = fl.drop(columns=[c for c in ['series_median_area_ha', 'series_size'] if c in fl.columns])   # re-runs stay identical
    med = pred.groupby(['province', 'crop'])['harvested_area_ha'].median().rename('series_median_area_ha')
    fl = fl.merge(med, on=['province', 'crop'])
    fl['series_size'] = np.where(fl['series_median_area_ha'] >= 1000, 'median area >= 1,000 ha', 'median area < 1,000 ha')
    fl.to_csv(os.path.join(R, 'anomalies_flagged_test.csv'), index=False)
    te_med = te.merge(med, on=['province', 'crop'])['series_median_area_ha']
    size = {'flagged': fl['series_size'].value_counts().to_dict(),
            'test_rows_small_series': int((te_med < 1000).sum()), 'test_rows': int(len(te))}
    json.dump(size, open(os.path.join(R, 'flagged_size_summary.json'), 'w'), indent=2)
    print(size)

    # 4. figures --------------------------------------------------------------------------------------------
    t_all = tm[tm['subset'] == 'all test rows'].set_index('model')
    # Figure 1: R2 by input set, ridge vs RNN
    sets = ['weather only', 'anomaly history only', 'weather + anomaly history']
    labels = ['Weather only', 'Anomaly history only', 'Weather + anomaly history']
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for j, (s, lab) in enumerate(zip(sets, labels)):
        for off, (model, color, name) in zip([0.14, -0.14], [(f'ridge window: {s}', BLUE, 'Ridge regression (same window)'),
                                                           (rnn[s], ORANGE, 'RNN')]):
            r = t_all.loc[model]
            ax.plot([r['R2_ci_low'], r['R2_ci_high']], [j + off, j + off], color=color, lw=2, solid_capstyle='round')
            ax.plot(r['R2'], j + off, 'o', ms=8, color=color, mec=SURFACE, mew=1.8,
                    label=name if j == 0 else None, zorder=3)
    ax.axvline(0, color=AXIS, lw=1.2, zorder=1)
    ax.text(0.003, 2.55, 'trend only = 0', color=MUTED, fontsize=8.5, va='center')
    ax.set_yticks(range(3), labels)
    ax.set_ylim(-0.6, 2.75)
    ax.set_xlabel('Share of test-year anomaly variance explained (R²), with 95% interval')
    ax.grid(axis='y', visible=False)
    ax.set_title('Weather adds nothing; past anomalies explain 16–19%', loc='left')
    ax.legend(loc='lower right', fontsize=9)
    fig.text(0.01, 0.01, 'Test years 2020–2025, 924 province-crop-years. Intervals resample whole province-crop series.',
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(args.figures, 'fig1_r2_by_input_set.png'), dpi=200)
    plt.close(fig)

    # Figure 2: permutation importance
    imp = pd.read_csv(os.path.join(R, 'permutation_importance.csv'))
    nice = {'temp_mean_c': 'Mean temperature', 'temp_min_c': 'Minimum temperature', 'temp_max_c': 'Maximum temperature',
            'precipitation_mm': 'Rainfall', 'humidity_mean_pct': 'Humidity', 'solar_radiation_mj_m2_day': 'Solar radiation',
            'wind_speed_ms': 'Wind speed', 'anomaly history': 'Past anomalies', 'crop': 'Crop (palay/corn)'}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), gridspec_kw={'width_ratios': [1.15, 1]}, sharex=True)
    v = imp[imp['kind'] == 'variable'].copy()
    v['label'] = v['name'].map(nice)
    v = v.sort_values('mse_increase_pct')
    y_ = imp[imp['kind'] == 'year in window'].copy()
    order = ['year t-5', 'year t-4', 'year t-3', 'year t-2', 'year t-1', 'year t (current)']
    y_ = y_.set_index('name').loc[order[::-1]].reset_index()
    for ax, d, lab, title in [(axes[0], v, 'label', 'By input variable'), (axes[1], y_, 'name', 'By year in the window')]:
        pos = np.arange(len(d))
        ax.barh(pos, d['mse_increase_pct'], height=0.45, color=BLUE, zorder=2)
        ax.errorbar(d['mse_increase_pct'], pos, xerr=d['sd_pct'], fmt='none', ecolor=INK2, elinewidth=1, capsize=0, zorder=3)
        ax.set_yticks(pos, d[lab])
        ax.axvline(0, color=AXIS, lw=1.2)
        ax.grid(axis='y', visible=False)
        ax.set_title(title, loc='left', fontsize=10.5)
        ax.set_xlabel('Test error increase when shuffled (%)')
        for p_, val, sd in zip(pos, d['mse_increase_pct'], d['sd_pct']):
            if val > 5:
                ax.text(val + sd + 0.5, p_, f'+{val:.0f}%', va='center', color=INK2, fontsize=8.5)
    fig.suptitle('What the main RNN relies on: last year’s anomaly, not the weather', x=0.01, ha='left',
                 fontsize=12, fontweight='bold')
    fig.text(0.01, 0.01, 'Permutation importance on test years 2020–2025; bars are means of 10 shuffles, lines one s.d.',
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(os.path.join(args.figures, 'fig2_permutation_importance.png'), dpi=200)
    plt.close(fig)

    # Figure 3: synthetic shocks
    sy = pd.read_csv(os.path.join(R, 'synthetic_detection_runs.csv'))
    s_mean = sy.groupby(['detector', 'shock'])['AUC_PR'].agg(['mean', 'std']).reset_index()
    det_style = [(main_rnn, ORANGE, 'RNN residual', 'o', -0.7), ('ridge window: weather + anomaly history', BLUE, 'Ridge residual', '^', 0.0),
                 ('no model (trend deviation only)', AQUA, 'No model (trend deviation)', 's', 0.7)]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for det, color, name, marker, dx in det_style:
        d = s_mean[s_mean['detector'] == det].sort_values('shock')
        x = d['shock'] * 100 + dx                      # small offsets so overlapping detectors stay visible
        ax.errorbar(x, d['mean'], yerr=d['std'], fmt='none', ecolor=color, elinewidth=1.2, capsize=0, zorder=2)
        ax.plot(x, d['mean'], '-', marker=marker, color=color, ms=8, mec=SURFACE, mew=1.6, label=name, zorder=3)
    base = float(sy['base_rate'].mean())
    ax.axhline(base, color=AXIS, lw=1.2)
    ax.text(15.2, base + 0.015, f'chance level ({base:.0%} of rows shocked)', color=MUTED, fontsize=8.5)
    ax.set_xticks([15, 25, 40], ['15%', '25%', '40%'])
    ax.set_xlabel('Size of the injected yield cut')
    ax.set_ylabel('AUC-PR (higher is better)')
    ax.set_ylim(0, 0.8)
    ax.grid(axis='x', visible=False)
    ax.set_title('Detecting injected crop losses: the RNN is no better than the trend alone', loc='left', fontsize=11)
    ax.legend(loc='upper left', fontsize=9)
    fig.text(0.01, 0.01, '20 random draws per shock size; 5% of test province-years cut; lines = ±1 s.d. across draws.',
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(args.figures, 'fig3_synthetic_detection.png'), dpi=200)
    plt.close(fig)

    # Figure 4: two flagged examples
    examples = [('Laguna', 'palay', 2024), ('Kalinga', 'palay', 2025)]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=False)
    for ax, (prov, crop, yr) in zip(axes, examples):
        g = pred[(pred['province'] == prov) & (pred['crop'] == crop) & (pred['year'] >= 2005)].sort_values('year')
        trend = np.exp(g['baseline'])
        exp_rnn = np.exp(g['baseline'] + g[main_rnn] * g['anom_scale'])
        ax.axvspan(2019.5, 2025.5, color=GRID, alpha=0.45, lw=0)
        low = g.loc[g['year'] == yr, 'yield_t_ha'].iloc[0] < np.exp(g.loc[g['year'] == yr, 'baseline'].iloc[0])
        ax.text(2025.35 if low else 2019.7, 0.97, 'test years', transform=ax.get_xaxis_transform(), color=MUTED,
                fontsize=8, va='top', ha='right' if low else 'left')   # keep the label clear of the flagged point
        ax.plot(g['year'], trend, color=MUTED, lw=2, label='Trend expectation')
        ax.plot(g['year'], exp_rnn, color=ORANGE, lw=2, label='RNN expectation')
        ax.plot(g['year'], g['yield_t_ha'], '-o', color=BLUE, ms=5, mec=SURFACE, mew=1.2, label='Observed yield')
        row = g[g['year'] == yr].iloc[0]
        ax.plot(yr, row['yield_t_ha'], 'o', ms=13, mfc='none', mec=INK, mew=1.6, zorder=4)
        below = row['yield_t_ha'] < np.exp(row['baseline'])
        ax.annotate(f'flagged {yr}', (yr, row['yield_t_ha']), xytext=(-78, 6) if below else (-66, -42),
                    textcoords='offset points', color=INK2, fontsize=8.5, ha='left',
                    arrowprops=dict(arrowstyle='-', color=MUTED, lw=1, shrinkB=7))
        ax.set_title(f'{prov} {crop}', loc='left', fontsize=10.5)
        ax.set_ylabel('Yield (t/ha)')
        ax.grid(axis='x', visible=False)
    axes[0].legend(loc='upper left', fontsize=8.5)
    fig.suptitle('Two flagged test years: observed yield far from what the RNN expected', x=0.01, ha='left',
                 fontsize=12, fontweight='bold')
    fig.text(0.01, 0.01, 'Flag rule: |residual − mean| > 2 s.d. of 2015–2019 residuals. Both series have > 15,000 ha harvested.',
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(os.path.join(args.figures, 'fig4_flagged_examples.png'), dpi=200)
    plt.close(fig)
    print('figures written to', args.figures)


if __name__ == '__main__':
    main()
