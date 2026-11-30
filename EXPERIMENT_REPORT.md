# RNN Experiment: Predicting Yield Anomalies of Palay and Corn in 78 Philippine Provinces

**Data:** `agriclimate_ml_ready.csv` (the validated dataset), 1987–2025.
**Task:** predict each province-crop-year's yield anomaly from a sequence of previous years, then flag years that are far from the prediction (the paper's prediction-based anomaly detection).
**Code:** `prepare_data.py`, `rnn_numpy.py`, `run_experiment.py`, `analyze_results.py`. All numbers below come from `results/`.

## Key findings

1. **Annual weather explains essentially none of the yield anomalies.** On the test years 2020–2025:
   - an RNN given only weather scores R² = −0.017 (95% interval −0.060 to 0.004);
   - ridge regression given only weather scores 0.005.
2. **Past anomalies explain 16–19%.** The best model is an LSTM that sees only the previous five years' anomalies: R² = 0.191 (0.104 to 0.283). Ridge regression with the same inputs reaches 0.163.
3. **Adding weather makes the RNN worse, not better.** The main RNN (weather + anomaly history) scores R² = 0.110, a drop of 0.082 (0.033 to 0.132) compared with history alone. For ridge regression, adding weather changes nothing (0.000).
4. **The RNN does not beat simpler models given the same inputs.** The 95% intervals for its differences from ridge regression and from gradient boosting all include zero (Section 2.2).
5. **Anomaly detection works, but the RNN adds little over the trend alone.**
   - With k = 2, 44 of the 924 test province-years are flagged.
   - On synthetic crop losses, the RNN residual detects about as well as the plain deviation from trend. With a 25% cut, AUC-PR is 0.381 against 0.373.
   - Almost half the flags (21 of 44) come from provinces with very small harvested areas, which are only 13% of the test rows.
6. **The provisional rainfall correction doesn't matter.** Removing rainfall changes the main RNN's R² by −0.003 (−0.016 to 0.008).

In short, with one weather value per province per year, the climate signal can't be detected. The predictable part of the anomaly comes from its own persistence. To test the paper's climate question properly, the inputs need season-aligned weather, ENSO and typhoon information (Section 4).

---

## 1. Design

### 1.1 Target: the yield anomaly

The anomaly follows the paper's definition: a standardized deviation from a province-specific trend, computed before and separately from any model.

- **Baseline.** For each province-crop series and year *t*, a straight line is fitted to log yield over the previous 10 years (at least 6 with data). Its value at *t* is the expected log yield. Only earlier years are used, and a series never crosses a province split.
- **Anomaly.** a = log(yield) − baseline. This is roughly the percentage deviation from trend.
- **Standardized anomaly.** z = a ÷ s, where s is the spread of a in that series over the training years only. Series with fewer than 8 training anomalies (Batanes, Dinagat Islands, Zamboanga Sibugay and the pre-split years of parent provinces) use the crop's median spread. The typical s is 0.099 for palay and 0.185 for corn, i.e. about ±10% and ±19% in yield.

### 1.2 Inputs: a sequence of years

To predict year *t*, the model reads the years *t*−L to *t*. Each year step holds:

- **7 weather variables:** mean, minimum and maximum temperature, rainfall, humidity, solar radiation and wind. Each is expressed as a deviation from the province's training-period mean, divided by its training standard deviation.
- **That year's anomaly z,** with a flag saying whether it is known. For year *t* itself it is set to 0 and marked unknown.
- **A crop flag:** corn = 1, palay = 0.

Three input sets are compared, using the same models and the same rows:

| Input set | Features per year step |
|---|---|
| Weather + anomaly history (main) | 7 weather + anomaly + known flag + crop |
| Weather only | 7 weather + crop |
| Anomaly history only | anomaly + known flag + crop |

### 1.3 Split

The split is chronological, by target year:

| Split | Target years | Rows |
|---|---|---|
| Training | 1993–2014 | 3,182 |
| Validation | 2015–2019 | 774 |
| Test | 2020–2025 | 924 |

- Targets start in 1993 because the baseline needs 6 earlier years.
- The rows cover 168 series: 156 province-crop pairs, plus separate segments before and after the 6 province splits.
- 12 test rows are missing: the Negros Island Region provinces in 2024–2025.

### 1.4 Models

| Model | What it sees | Settings chosen on validation |
|---|---|---|
| Trend only | nothing (predicts z = 0) | – |
| Last year's anomaly | z of year *t*−1 | – |
| Ridge, current-year weather | year *t* weather + crop | α = 10,000 |
| Ridge, window | the same window as the RNN, flattened | weather + history: α = 1,000, L = 5; weather only: α = 10,000, L = 3; history only: α = 100, L = 5 |
| Gradient boosting, window | same window, weather + history | depth 2, learning rate 0.1, 100 trees, L = 5 |
| **RNN** | the window as a sequence | see below |

**The RNN.** It is a single recurrent layer (GRU or LSTM), and the last hidden state is read out by a linear layer to predict z.

- **Implementation.** No deep-learning library is installed and package installs were blocked, so both cells are written in NumPy (`rnn_numpy.py`) with backpropagation through time.
- **Gradient check.** Gradients were checked against finite differences. The largest relative error is 4×10⁻⁷ for the GRU and 5×10⁻⁵ for the LSTM, and the LSTM's worst cases are entries whose gradients are about 10⁻⁷.
- **Training.**
  - AdamW, learning rate 0.001, batch 64.
  - Gradient-norm clipping at 1.
  - Early stopping on validation MSE (patience 60, at most 400 epochs).
- **Settings search.** Cell {GRU, LSTM} × hidden units {4, 8, 16} × weight decay {0.001, 0.01, 0.1} × window L {3, 5}, with 3 seeds each and for each input set. That is 324 training runs. The setting with the lowest mean validation MSE was kept.
- **Final models.** The chosen setting was trained with 10 seeds. The reported RNN is the average of the 10.

| RNN | Chosen setting | Validation R² (3-seed mean) |
|---|---|---|
| Weather + anomaly history (main) | GRU, 8 units, decay 0.1, L = 5 | 0.130 |
| Weather only | GRU, 16 units, decay 0.001, L = 3 | 0.012 |
| Anomaly history only | LSTM, 16 units, decay 0.1, L = 5 | 0.156 |

For weather only, every setting stopped after about 3 epochs: there was nothing in the weather that carried over to the validation years.

### 1.5 Anomaly flags

This applies the paper's rule, with the mean handled consistently:

- **Residual.** e = z − ẑ, from the main RNN.
- **Flag rule.** Flag when |e − μₑ| > k·σₑ, where μₑ = −0.058 and σₑ = 0.837 come from the validation residuals.
- **Threshold.** k = 2 is the main setting; 2.5 and 3 are also reported.

### 1.6 Synthetic crop losses

There are no province-level event labels yet. As the paper allows, detection was tested with synthetic shocks:

1. Pick 5% of the labelled test province-years (46 rows) at random.
2. Cut their yield by 15%, 25% or 40%.
3. Rebuild the anomalies and sequences, and score them with the already-trained models.
4. Repeat 20 times per shock size.

Three detectors are compared, each with thresholds from validation:

- the RNN residual;
- the ridge residual;
- no model, i.e. the anomaly z itself (deviation from trend).

### 1.7 What the RNN relies on

Permutation importance was measured on the test rows. One input variable at a time is shuffled across rows (all years of the window together), or one year of the window is shuffled at a time. The test MSE increase is the average of 10 shuffles.

### 1.8 Uncertainty

95% intervals come from a bootstrap that resamples whole province-crop series (1,000 resamples for single models, 2,000 for paired differences). The test period has only six years, so the intervals don't capture year-to-year uncertainty.

---

## 2. Results

### 2.1 Prediction accuracy (test years 2020–2025)

R² is the share of the test-period anomaly variance explained. Below 0 means worse than predicting the test-period average. RMSE and MAE are in standardized anomaly units. The yield columns convert predictions back to t/ha. "Large series" means province-crop series with a median harvested area of at least 1,000 ha (800 of the 924 test rows).

| Model | Valid R² | Test R² (95% CI) | RMSE | MAE | r | Yield RMSE (t/ha) | Yield MAPE (%) | Test R², large series |
|---|---|---|---|---|---|---|---|---|
| Trend only (z = 0) | −0.002 | −0.014 (−0.046 to −0.001) | 0.933 | 0.582 | – | 0.325 | 8.00 | −0.009 |
| Last year's anomaly | −0.130 | −0.217 (−0.596 to 0.142) | 1.022 | 0.582 | 0.39 | 0.310 | 7.45 | −0.184 |
| Ridge, current-year weather | −0.007 | 0.005 (−0.005 to 0.008) | 0.924 | 0.571 | 0.08 | 0.312 | 7.68 | 0.000 |
| Ridge, window: weather only | 0.002 | 0.005 (−0.021 to 0.015) | 0.924 | 0.575 | 0.11 | 0.317 | 7.84 | 0.007 |
| Ridge, window: history only | 0.190 | 0.163 (−0.048 to 0.372) | 0.848 | 0.496 | 0.42 | 0.269 | 6.56 | 0.176 |
| Ridge, window: weather + history | 0.168 | 0.162 (−0.009 to 0.330) | 0.848 | 0.518 | 0.41 | 0.276 | 6.84 | 0.133 |
| Gradient boosting, window: weather + history | 0.160 | 0.159 (0.063 to 0.256) | 0.849 | 0.516 | 0.40 | 0.276 | 6.78 | 0.152 |
| **RNN (GRU): weather only** | 0.011 | −0.017 (−0.060 to 0.004) | 0.934 | 0.590 | 0.04 | 0.332 | 8.20 | −0.017 |
| **RNN (LSTM): history only** | 0.156 | **0.191 (0.104 to 0.283)** | 0.833 | 0.503 | 0.44 | 0.272 | 6.66 | 0.171 |
| **RNN (GRU): weather + history (main)** | 0.148 | 0.110 (0.062 to 0.158) | 0.874 | 0.538 | 0.35 | 0.292 | 7.22 | 0.109 |
| RNN (GRU): main without rainfall | 0.147 | 0.113 (0.061 to 0.166) | 0.873 | 0.536 | 0.34 | 0.289 | 7.13 | 0.108 |

![Test R² by input set](figures/fig1_r2_by_input_set.png)

**Seed-to-seed spread.** Single seeds of the main RNN vary a lot: test R² averages 0.052 ± 0.063 and ranges from −0.106 to 0.111. Averaging the 10 seeds lifts it to 0.110, so report the averaged model. The history-only LSTM is stable at 0.189 ± 0.009 per seed.

**Converting to yield.** The best models cut the yield error from 0.325 t/ha (trend only) to about 0.27 t/ha, and MAPE from 8.0% to about 6.6%.

### 2.2 Paired comparisons

Each row is the difference in test R² between two models, with a 95% bootstrap interval.

| Question | ΔR² | 95% interval | Resamples where the first model wins |
|---|---|---|---|
| Does weather add to anomaly history? (RNN) | −0.082 | −0.132 to −0.033 | 0% |
| Does weather add to anomaly history? (ridge) | −0.000 | −0.056 to +0.050 | 45% |
| Does weather alone beat the trend? (RNN) | −0.003 | −0.018 to +0.007 | 27% |
| Does weather alone beat the trend? (ridge) | +0.019 | +0.009 to +0.032 | 100% |
| RNN vs ridge, same inputs (weather + history) | −0.053 | −0.197 to +0.087 | 22% |
| RNN vs ridge, same inputs (history only) | +0.028 | −0.126 to +0.183 | 56% |
| RNN vs gradient boosting, same inputs | −0.050 | −0.108 to +0.007 | 5% |
| Main RNN with vs without rainfall | −0.003 | −0.016 to +0.008 | 28% |

The only gain from weather is ridge's +0.019 over the trend. That gain comes mostly from shifting the average prediction, not from tracking which province-years do well or badly: its correlation with the observed anomalies is only 0.11.

### 2.3 By test year

Test R² for each year:

| Year | Rows | Mean observed anomaly | Ridge, history only | RNN, history only | Main RNN | RNN, weather only |
|---|---|---|---|---|---|---|
| 2020 | 156 | −0.091 | 0.257 | 0.228 | 0.190 | −0.031 |
| 2021 | 156 | −0.112 | 0.034 | 0.033 | −0.033 | −0.043 |
| 2022 | 156 | −0.059 | −0.203 | 0.253 | 0.103 | −0.004 |
| 2023 | 156 | −0.061 | 0.299 | 0.222 | 0.175 | 0.004 |
| 2024 | 150 | −0.319 | 0.202 | 0.156 | 0.087 | −0.087 |
| 2025 | 150 | −0.020 | 0.388 | 0.266 | 0.143 | −0.003 |

- **2024 had by far the largest average shortfall.** Press reports at the time attributed 2024 palay losses to El Niño (see Sources). The weather-only models anticipated almost none of it: their mean predictions for 2024 were −0.074 (ridge) and −0.035 (RNN), against −0.319 observed. That fits the view that calendar-year averages at one grid point miss the seasonal dry spells that matter for the crop.
- **The history-only RNN is the steadiest model across years.** Ridge regression drops to −0.203 in 2022.

### 2.4 What the main RNN relies on

![Permutation importance](figures/fig2_permutation_importance.png)

- **Past anomalies matter; weather doesn't.** Shuffling the past anomalies raises test error by 20.1% (s.d. 1.3). Shuffling any single weather variable changes it by between −0.5% and +0.6%, which is within shuffle noise.
- **Last year dominates.** By year, last year (*t*−1) dominates at +14.1%. The current year's inputs add +0.9%, and the other years +1.3% or less.
- **Why last year matters.** It fits how the target is built. The 10-year trend adjusts slowly, so a series that jumps above or below its trend tends to stay there for a while. The RNN learns that persistence.

### 2.5 Flagged anomalies (test years)

- **How many are flagged.** At k = 2 the main RNN flags 44 province-years: 21 below and 23 above expectation. At k = 2.5 it flags 26, and at k = 3 it flags 18.
- **Where they fall.** By year: 1 in 2020, 8 in 2021, 7 in 2022, 9 in 2023, 11 in 2024 and 8 in 2025. By crop: 23 palay and 21 corn.
- **Small series dominate.** 21 of the 44 come from series with a median harvested area under 1,000 ha, such as Batanes palay (about 60 ha), Benguet corn, Catanduanes corn and Camiguin corn. Those series hold only 124 of the 924 test rows. Their swings mostly reflect the small samples behind them, so list them separately or weight flags by area.

Largest flags in series with a median area of at least 1,000 ha (all 44 are in `results/anomalies_flagged_test.csv`):

| Province | Crop | Year | Direction | Observed (t/ha) | Trend expected | RNN expected | Score | Area that year (ha) |
|---|---|---|---|---|---|---|---|---|
| Sulu | corn | 2022 | above | 1.75 | 1.06 | 1.09 | 7.07 | 862 |
| Catanduanes | palay | 2025 | above | 3.64 | 2.81 | 2.85 | 3.77 | 7,027 |
| Kalinga | palay | 2025 | above | 4.82 | 3.80 | 3.74 | 3.46 | 28,752 |
| Sulu | corn | 2023 | above | 1.78 | 1.34 | 1.43 | 3.36 | 615 |
| Catanduanes | palay | 2024 | above | 3.27 | 2.67 | 2.63 | 3.36 | 6,394 |
| Aurora | palay | 2021 | above | 4.42 | 3.97 | 3.94 | 3.34 | 26,072 |
| Ifugao | palay | 2025 | above | 3.35 | 2.58 | 2.52 | 3.31 | 9,580 |
| Negros Oriental | corn | 2023 | above | 0.86 | 0.74 | 0.71 | 2.77 | 55,907 |
| Laguna | palay | 2024 | below | 3.93 | 4.67 | 4.62 | −2.73 | 29,206 |
| Catanduanes | palay | 2023 | below | 2.45 | 2.95 | 2.94 | −2.72 | 7,271 |
| Sorsogon | palay | 2025 | below | 3.45 | 4.41 | 4.37 | −2.70 | 30,120 |
| Kalinga | corn | 2024 | below | 3.48 | 4.28 | 4.23 | −2.49 | 15,966 |

Score is (e − μₑ) ÷ σₑ, so |score| > 2 is a flag at k = 2. The size filter uses each series' median area over all years, so Sulu corn (median 1,380 ha) is included even though its area fell below 1,000 ha in 2022–2023.

![Flagged examples](figures/fig4_flagged_examples.png)

**The RNN changes the expectation only slightly.** In every row, the RNN's expected yield is close to the trend expectation. Flagging with the RNN is therefore nearly the same as flagging deviations from trend. The paper's next step is to match these flags against documented events (typhoons, drought, pests).

### 2.6 Detecting synthetic crop losses

Each cell is the mean of 20 random draws. Chance-level AUC-PR is 0.05, because 5% of rows were shocked.

| Yield cut | Detector | Flagged | Precision | Recall | F1 | AUC-PR |
|---|---|---|---|---|---|---|
| 15% | RNN residual | 58.5 | 0.240 | 0.308 | 0.270 | 0.185 |
| 15% | Ridge residual | 56.0 | 0.198 | 0.242 | 0.217 | 0.158 |
| 15% | No model (trend deviation) | 52.9 | 0.248 | 0.288 | 0.266 | 0.183 |
| 25% | RNN residual | 82.2 | 0.356 | 0.637 | 0.457 | 0.381 |
| 25% | Ridge residual | 87.6 | 0.314 | 0.598 | 0.411 | 0.326 |
| 25% | No model (trend deviation) | 74.0 | 0.386 | 0.621 | 0.475 | 0.373 |
| 40% | RNN residual | 111.2 | 0.381 | 0.918 | 0.538 | 0.669 |
| 40% | Ridge residual | 115.1 | 0.352 | 0.879 | 0.502 | 0.528 |
| 40% | No model (trend deviation) | 104.9 | 0.400 | 0.911 | 0.556 | 0.667 |

![Synthetic detection](figures/fig3_synthetic_detection.png)

- **Larger cuts are easier to find.** A 40% loss is found more than 90% of the time; a 15% loss is found less than a third of the time.
- **The RNN residual and the plain trend deviation perform about the same,** and both beat the ridge residual.
- **Precision is understated.** Real anomalies in the test years count as false alarms in this test, so precision is understated for every detector alike.

---

## 3. What this means for the paper

1. **The answer to "how much do climate sequences explain?" is clear, but negative for this data.**
   - With annual weather at one grid cell per province, weather explains about 0% of yield anomalies out of sample. That holds for linear, gradient-boosting and RNN models alike.
   - The 16–19% that can be predicted comes from the anomaly's own persistence.
   - The Introduction already says that a modest climate share would be informative. This result supports that framing.
2. **Present the RNN with its baselines and the three-way input comparison.** The weather-only versus history-only versus both comparison is the cleanest evidence. The RNN does not beat ridge regression or gradient boosting here, so say so.
3. **Prediction-based anomaly detection is usable, but report it carefully.**
   - The flags are only slightly different from deviations from trend.
   - Filter or weight by harvested area.
   - Validate the flags against documented events before calling them climate-related.
4. **Give climate a fair test in a next round.**
   - Seasonal or monthly weather aligned to the wet and dry season crops.
   - Weather averaged over farmland rather than one point.
   - ENSO (ONI) and typhoon exposure.
   - PSA's semester data by ecosystem (irrigated versus rainfed palay).

   The 2024 shortfall, which the weather-only models missed, is a natural case study.

## 4. Limitations

- **One test period.** The test covers six years. The intervals resample provinces, not years, so they understate year-to-year uncertainty.
- **Rainfall for 2017–2025** is the provisional divide-by-24 correction. Removing rainfall made no difference (Section 2.2), but a clean re-download is still needed.
- **Synthetic shocks only.** No documented-event labels were used yet. Shocks were applied to yields only, and only as cuts, not gains.
- **Anomaly definition.** One definition was used: a causal 10-year linear trend. Other baselines (for example a full-period trend) could change the share that persistence explains.
- **Model scope.** The search was modest: one recurrent layer and no dropout. The finding that weather carries no signal is consistent across all model families, which makes it unlikely to be an artefact of RNN tuning.
- **Small series.** Series with small harvested areas add noise to both the targets and the flags.

## 5. Files and re-running

| File | Contents |
|---|---|
| `run_experiment.py` | The full experiment: targets, baselines, RNN search and final models, flags, synthetic shocks, importance |
| `analyze_results.py` | Paired comparisons, by-year results, flag breakdown, figures |
| `prepare_data.py` | Anomaly targets and sequences |
| `rnn_numpy.py` | GRU and LSTM in NumPy, with a gradient check (`python rnn_numpy.py`) |
| `results/test_metrics.csv` | Table 2.1 (plus the large-series subset) |
| `results/paired_comparisons.csv` | Table 2.2 |
| `results/test_metrics_by_year.csv` | Table 2.3 |
| `results/permutation_importance.csv` | Figure 2 values |
| `results/anomalies_flagged_test.csv` | All 44 flagged province-years |
| `results/synthetic_detection_runs.csv` | Every synthetic draw (summary in `synthetic_detection_summary.csv`) |
| `results/hp_search_rnn.csv`, `hp_search_rnn_summary.csv` | All 324 search runs |
| `results/predictions.csv` | Every model's prediction for every row |
| `results/run_info.json` | Chosen settings, thresholds, sample sizes, software versions |

```bash
python run_experiment.py --data agriclimate_ml_ready.csv --out results     # about 13–14 minutes on 2 CPU cores
python analyze_results.py --results results --figures figures
```

All seeds are fixed. A clean re-run from a fresh folder reproduced every result file and figure byte for byte; only the recorded run times differ. Software: Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1.

## Sources

- [Inquirer – Prolonged El Niño curbed third quarter palay output (September 2024)](https://business.inquirer.net/480553/prolonged-el-nino-curbed-third-quarter-palay-output)
- [DigiCast Negros – El Niño causes nearly 12% drop in NegOcc 2024 palay production](https://digicastnegros.com/el-nino-causes-nearly-12-drop-in-negocc-2024-palay-production)
