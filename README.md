# Detecting Yield Anomalies in Philippine Agriculture

A Climate-Informed RNN Study Integrating PSA and Open Climate Data

This repository holds the dataset, preprocessing pipeline, models and evaluation code for a study asking how much of the year-to-year variation in provincial palay and corn yield anomalies in the Philippines can be explained by annual climate variables.

**The short answer is approximately none.** Every weather-only model tested ridge regression, gradient boosting, GRU and LSTM; returns a test R² between -0.017 and 0.005, at or below a trend-only baseline. What is predictable comes from the persistence of the anomaly itself. The paper argues this is a limit of annual climate data at ~0.5° spacing rather than an absence of a climate–yield relationship, and specifies what a sharper test would require.

**Paper:** ***
**Authors:** Franco Sebastian A. Foronda, Lucci Ania Luisse J. Fagela, Xygfrid Bante L. Abella
**Institution:** University of the Cordilleras, Baguio City, Philippines

---

## Data

| Source | What it provides | Resolution |
| --- | --- | --- |
| [PSA OpenSTAT](https://openstat.psa.gov.ph/) | Production and harvested area for palay and corn, 1987-2025 | Province-year |
| [NASA POWER](https://power.larc.nasa.gov/) | Seven annual climate variables: mean, minimum and maximum temperature, rainfall, humidity, solar radiation, wind | 0.5° × 0.625° grid |

The panel covers **78 provinces, two crops, 1987–2025**. Because the anomaly target needs a ten-year look-back, modelled years begin in 1993. That gives 168 series, 156 province-crop pairs plus extra segments around six provinces that were split during the period.

Yield is derived as production ÷ harvested area (t/ha). Each province is assigned a single NASA POWER grid cell; seven province pairs fall in the same cell and therefore share identical climate inputs, which is one of the limitations discussed in the paper.

NASA POWER data is public domain. PSA OpenSTAT data is published by the Philippine Statistics Authority under its own terms; the licence in this repository covers the code, not the source data.

### Validation

Raw records passed through 51 validation checks before entering the panel (unit consistency, implausible yields, missing-year handling, province renames and splits, duplicated rows). Every correction is recorded in `⟨path/to/changelog⟩` so that any derived figure can be traced back to the raw record it came from.

One known issue: rainfall records from 2017 onward use a provisional unit correction. Removing rainfall entirely moves test R² by 0.003, within the bootstrap interval, so the correction does not drive any reported result.

---

## The target

Yields have risen substantially since 1987 for reasons largely unrelated to weather: irrigation, seed, fertiliser. Modelling yield directly would mostly model that trend, so the target is a detrended anomaly:

1. **Baseline** — a linear trend on log yield over the previous ten years, requiring at least six years with data.
2. **Anomaly** — `a = log(yield) − baseline`, a proportional deviation from the series' own recent trend.
3. **Standardised** — `z = a / s`, where `s` is computed from training years only. In practice `s ≈ 0.099` for palay (about ±10%) and `≈ 0.185` for corn (about ±19%).

The baseline is causal: only earlier years enter the fit. The target is computed before and independently of any model, so it is not a model residual.

---

## Experimental design

Three input sets are compared over identical rows:

1. Weather + anomaly history
2. Weather only
3. Anomaly history only

This is what makes the result attributable. If the weather-only set does nothing, that is a statement about the inputs rather than about the model.

**Models.** Five baselines (trend only, last year's anomaly, two ridge regressions, gradient boosting) and a recurrent network, one GRU or LSTM layer with a linear output, implemented in NumPy with backpropagation through time and gradient-checked against finite differences. 324 search configurations, then a ten-seed average.

**Split.** Chronological, not random.

| Split | Years | Rows |
| --- | --- | --- |
| Train | 1993–2014 | 3,182 |
| Validation | 2015–2019 | 774 |
| Test | 2020–2025 | 924 |

Trend baselines and standardisation statistics come from training years only. Architecture and thresholds were fixed on validation; the test set was evaluated once.

**Flagging.** A row is flagged when `|e − μₑ| > k·σₑ`, where `e = z − predicted z`. The mean `μₑ = −0.058` and `σₑ = 0.837` come from validation residuals. Main threshold `k = 2`, with 2.5 and 3 reported alongside.

**Detection evaluation.** Ground-truth shortfall labels do not exist, so losses were injected: 5% of test province-years cut by 15%, 25% or 40%, repeated 20 times, scored by precision, recall, F1 and AUC-PR. Confidence intervals resample whole province-crop series rather than individual rows.

---

## Headline results

Test R², with 95% bootstrap intervals where reported:

| Model | Inputs | Test R² |
| --- | --- | --- |
| LSTM | Anomaly history only | **0.191** (0.104, 0.283) |
| Ridge | Weather + history | 0.162 |
| Gradient boosting | Weather + history | 0.159 |
| RNN | Weather + history | 0.110 (0.062, 0.158) |
| Ridge | Weather only | 0.005 |
| Trend only | — | −0.014 |
| RNN | Weather only | −0.017 (−0.060, 0.004) |
| Last year's anomaly | — | −0.217 |

Adding weather to the recurrent model **lowers** its R² by 0.082 (-0.132, −0.033); 0% of bootstrap resamples favour including it.

Permutation importance tells the same story: shuffling past anomalies raises test error by 20.1% (s.d. 1.3), of which 14.1 points come from the preceding year alone, while shuffling any single weather variable changes error by between −0.5% and +0.6% — inside shuffle noise.

The 2024 crop year is the clearest single case. The mean observed anomaly was −0.319, roughly three times any other test year, and contemporary reporting attributed the shortfall to a prolonged El Niño. The weather-only models predicted −0.074 (ridge) and −0.035 (RNN).

---

Runs are seeded; reported figures are ten-seed averages. Single seeds of the weather + history RNN vary considerably (R² 0.052 ± 0.063, range −0.106 to 0.111), so a single-seed run will not reproduce the table above. The history-only LSTM is much steadier at 0.189 ± 0.009.

## Limitations

Six test years, so intervals reflect variation across provinces rather than across years. Detection was evaluated on synthetic shocks, so flags should not be described as climate-related. One anomaly definition throughout, which means genuine agronomic persistence cannot be separated from a property of the baseline. The architecture search was modest: one recurrent layer, no dropout, a bounded grid.

## Citation

```bibtex
@inproceedings{ph2026yieldrnn,
  title     = {Detecting Yield Anomalies in Philippine Agriculture: A Climate-Informed RNN Study Integrating PSA and Open Climate Data},
  author    = {Foronda, Franco Sebastian A. and Fagela, Lucci Ania Luisse J. and Abella, Xygfrid Bante L.},
  booktitle = {⟨proceedings⟩},
  year      = {⟨year⟩}
}
```

## License

MIT — see [LICENSE](LICENSE). Source data remains subject to the terms of PSA and NASA POWER.
