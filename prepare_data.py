"""
prepare_data.py
Builds yield-anomaly targets and year sequences from agriclimate_ml_ready.csv.

Target (defined before and separately from any model)
    baseline_t  = log-yield expected from a linear trend fitted to the previous 10 years of the same
                  province-crop series (at least 6 years with data; never crosses a boundary split)
    anom_t      = log(yield_t) - baseline_t                (about the % deviation from trend)
    z_t         = anom_t / s                                (s = spread of anom over TRAINING years for that series)
Only past years enter baseline_t and only training years enter s, so nothing from validation or test
years leaks into the target.

Inputs for the year-t target: a window of L previous years plus year t. Each step holds
    7 weather variables as anomalies from the province's training-period mean, divided by its training s.d.
    z of that year (0 for year t itself, or if unknown) and a flag saying whether it is known
    a crop flag (corn = 1, palay = 0)
"""
import numpy as np
import pandas as pd

CLIMATE = ['temp_mean_c', 'temp_min_c', 'temp_max_c', 'precipitation_mm', 'humidity_mean_pct',
           'solar_radiation_mj_m2_day', 'wind_speed_ms']
SPLITS = {'train': (1987, 2014), 'valid': (2015, 2019), 'test': (2020, 2025)}
TRAIN_END = SPLITS['train'][1]
FIRST_YEAR = 1987


def split_of(year):
    for name, (a, b) in SPLITS.items():
        if a <= year <= b:
            return name
    return None


def load(path):
    return load_frame(pd.read_csv(path))


def load_frame(df):
    df = df.copy()
    df['boundary_flag'] = df['boundary_flag'].fillna('')
    df['segment'] = (df['boundary_flag'] == '').astype(int)       # parent provinces: 0 before a split, 1 after
    df = df.sort_values(['province', 'crop', 'year']).reset_index(drop=True)
    df['log_yield'] = np.where(df['label_status'] == 'ok', np.log(df['yield_t_ha']), np.nan)
    return df


def add_anomalies(df, window=10, min_years=6, min_train_for_scale=8):
    base = np.full(len(df), np.nan)
    for _, idx in df.groupby(['province', 'crop', 'segment']).groups.items():
        sub = df.loc[idx]
        years = sub['year'].to_numpy()
        ly = sub['log_yield'].to_numpy()
        for j, t in enumerate(years):
            m = (years >= t - window) & (years <= t - 1) & ~np.isnan(ly)
            if m.sum() >= min_years:
                slope, icpt = np.polyfit(years[m] - t, ly[m], 1)
                base[idx[j]] = icpt                                # value of the fitted line at year t
    df['baseline'] = base
    df['anom'] = df['log_yield'] - df['baseline']
    tr = df[(df['year'] <= TRAIN_END) & df['anom'].notna()]
    per_series = tr.groupby(['province', 'crop', 'segment'])['anom'].agg(['std', 'count'])
    good = per_series[per_series['count'] >= min_train_for_scale]
    pooled = good.groupby(level='crop')['std'].median()
    key = list(zip(df['province'], df['crop'], df['segment']))
    s = pd.Series(key).map(good['std'].to_dict()).to_numpy(dtype=float)
    fallback = df['crop'].map(pooled).to_numpy(dtype=float)
    df['anom_scale'] = np.where(np.isnan(s), fallback, s)
    df['scale_pooled'] = np.isnan(s)
    df['z'] = df['anom'] / df['anom_scale']
    df['split'] = df['year'].map(split_of)
    return df


def add_climate_anomalies(df):
    tr = df[(df['year'] <= TRAIN_END) & (df['crop'] == 'palay')]
    mu = tr.groupby('province')[CLIMATE].mean()
    sd = tr.groupby('province')[CLIMATE].std()
    for c in CLIMATE:
        df[c + '_z'] = (df[c] - df['province'].map(mu[c])) / df['province'].map(sd[c])
    return df


def feature_names(climate=CLIMATE):
    return [c + '_z' for c in climate] + ['z_lag', 'z_known', 'corn']


def build_sequences(df, L, climate=CLIMATE):
    """One sample per labelled province-crop-year with a target z and a full window of L previous years."""
    clim_cols = [c + '_z' for c in climate]
    D = len(clim_cols) + 3
    X, y, meta = [], [], []
    for (prov, crop, seg), sub in df.groupby(['province', 'crop', 'segment']):
        sub = sub.set_index('year')
        # climate for the window can come from any year of the province (it does not depend on the segment)
        clim = df[(df['province'] == prov) & (df['crop'] == crop)].set_index('year')[clim_cols]
        for t, row in sub.iterrows():
            if np.isnan(row['z']) or t - L < FIRST_YEAR:
                continue
            seq = np.zeros((L + 1, D))
            for j, k in enumerate(range(t - L, t + 1)):
                seq[j, :len(clim_cols)] = clim.loc[k].to_numpy()
                if k < t and k in sub.index and not np.isnan(sub.at[k, 'z']):
                    seq[j, len(clim_cols)] = sub.at[k, 'z']
                    seq[j, len(clim_cols) + 1] = 1.0
                seq[j, len(clim_cols) + 2] = 1.0 if crop == 'corn' else 0.0
            X.append(seq)
            y.append(row['z'])
            meta.append({'province': prov, 'crop': crop, 'segment': seg, 'year': int(t), 'split': row['split'],
                         'yield_t_ha': row['yield_t_ha'], 'baseline': row['baseline'], 'anom_scale': row['anom_scale'],
                         'harvested_area_ha': row['harvested_area_ha'], 'precip_qc': row['precip_qc']})
    return np.asarray(X), np.asarray(y), pd.DataFrame(meta)


def prepare(path, L, climate=CLIMATE):
    return prepare_frame(pd.read_csv(path), L, climate)


def prepare_frame(frame, L, climate=CLIMATE):
    df = add_climate_anomalies(add_anomalies(load_frame(frame)))
    X, y, meta = build_sequences(df, L, climate)
    return df, X, y, meta
