# RACE — FastF1 Telemetry & Machine Learning Platform

**RACE** is an interactive Formula 1 telemetry and machine learning dashboard built with Python, **FastF1**, **Scikit-Learn**, **Plotly**, and **Streamlit**. On 159 driver-race entries from 8 Grand Prix in the 2024 F1 season (validated with 5-fold `StratifiedGroupKFold` grouped by race `Event`), **Logistic Regression** achieves the strongest cross-validated performance at **93.39% CV ROC-AUC**, **73.31% CV PR-AUC**, and **0.228 CV Log Loss**.

> 

---

## Architecture

```mermaid
flowchart LR
    A["FastF1 API / Local Cache"] --> B["ml_engine.py"]
    C["data/fastf1_dataset.csv<br/>(159 rows, 8 races)"] --> B
    D["data/fastf1_laps.csv<br/>(8,527 laps)"] --> B
    B --> E["Podium Classifiers<br/>(StratifiedGroupKFold by Event)"]
    B --> F["Tyre Degradation<br/>(Per-Event 107% Quick-Lap Filter)"]
    E --> G["app.py<br/>Streamlit 3-Tab Dashboard"]
    F --> G
```

---

## Model Benchmark Results (Real Evaluated Output)

Evaluated using **`StratifiedGroupKFold` (5 folds grouped by `Event`)** so no race appears in both training and test folds. Holdout fold shown below: **Bahrain Grand Prix** and **Saudi Arabian Grand Prix** (`Train = 119`, `Test = 40`, positive podium rate ~15%).

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Log Loss | CV ROC-AUC | CV PR-AUC | CV Log Loss |
|---|---|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 90.00% | 100.00% | 33.33% | 50.00% | **95.10%** | **84.26%** | **0.212** | **93.39%** | **73.31%** | **0.228** |
| Random Forest | 90.00% | 75.00% | 50.00% | 60.00% | 94.61% | 78.76% | 0.227 | 89.98% | 67.47% | 0.263 |
| Gradient Boosting | 92.50% | 71.43% | 83.33% | 76.92% | 94.61% | 64.96% | 0.259 | 89.87% | 65.61% | 0.391 |

**Key takeaway:** On a small tabular dataset (159 rows), the regularized linear baseline (**Logistic Regression**) outperforms both tree ensembles on cross-validated ROC-AUC, PR-AUC, and Log Loss.

---

## Tyre Degradation Linear Regression (Bundled Multi-Circuit Laps)

Fitted on `data/fastf1_laps.csv` after circuit-relative 107% quick-lap filtering (`pick_quicklaps` for live FastF1 sessions; per-`Event` 107% threshold for CSV data) with approximate fuel correction (`0.050 s/lap`).

| Compound | Valid Laps (`n`) | Slope (s/lap) | Intercept (s) | R² |
|---|---|---|---|---|
| SOFT | 458 | -0.2228 | 99.105 | 0.0328 |
| MEDIUM | 2,007 | -0.1090 | 88.972 | 0.0179 |
| HARD | 4,558 | -0.1549 | 91.764 | 0.0504 |

> **Why are pooled slopes negative and R² low?** Pooling multiple circuits with different lap lengths (e.g., Austria ~68 s vs. Bahrain ~95 s) in a single linear fit confounds tyre age with track length. Select a single Grand Prix session in the dashboard for cleaner single-circuit inspection, and do not interpret pooled cross-circuit slopes as physical tyre wear. No metrics are hardcoded or overridden—if a compound has `< 10` valid laps, the UI reports insufficient data explicitly.

---

## Dashboard Views

1. **Podium Predictor** — Predicted P1/P2/P3 podium cards with FastF1 driver headshots (`HeadshotUrl`), Actual vs. Predicted match strip, full-grid probability bar chart, and a collapsible custom driver scenario tuner.
2. **Race Results & Drivers** — Official classification table (with driver photos), Grid vs. Final Finish scatter, and Average Pace vs. Consistency (`σ`) scatter.
3. **Model Benchmarks** — Evaluation table (with `StratifiedGroupKFold` metadata), ROC-AUC curves, Random Forest feature importances, plus collapsible Confusion Matrices and Grid Sensitivity Curve (P1–P20).
4. **Tyre Degradation** — Fuel-corrected linear regression per compound (`SOFT`, `MEDIUM`, `HARD`) reporting true slope, intercept, `R²`, and sample count (`n`).

---

## Quick Start

```bash
# 1. Install pinned dependencies (tested on Python 3.14.6)
pip install -r requirements.txt

# 2. Run offline unit tests
python -m unittest tests/test_race.py -v

# 3. Launch the Streamlit dashboard
streamlit run app.py

# 4. (Optional) Build a multi-season pre-race dataset (zero post-race leakage)
python build_dataset.py --years 2022 2023 2024 2025
```

On Windows, you can also run:

```powershell
.\run.bat
```

---

## Frequently Asked Questions & Known Limitations

### How is data leakage prevented during validation?
All models are wrapped in a Scikit-Learn `Pipeline` (`ColumnTransformer` with `StandardScaler` + `OneHotEncoder`), so preprocessing is fitted only on each training fold. Cross-validation uses `StratifiedGroupKFold` grouped by `Event` so drivers from the same race never split across train and test.

### Can this app make true pre-race predictions today?
**Not yet.** The current feature set includes post-race telemetry (`FastestLapTimeSec`, `Consistency_Std`, `TopSpeed_ST`). Treat current predictions as retrospective pace-to-podium analysis. Future work: replace post-race features with pre-race qualifying gap to pole (%) and rolling driver/constructor form across 2022–2024 seasons.

### What happens if live FastF1 loading fails or runs offline?
The app sets `is_fallback=True`, displays an explicit warning banner in the UI, and serves the bundled fallback session **without** relabeling its year or Grand Prix name. Missing weather fields display `N/A` instead of placeholder temperatures.

### Why are dependencies pinned in `requirements.txt`?
The repo pins tested versions (`streamlit==1.58.0`, `fastf1==3.8.3`, `scikit-learn==1.9.0`, `pandas==2.3.3`, `numpy==2.4.6`, `plotly==5.24.1`) to ensure reproducible installs and avoid breaking changes across major releases (e.g., `pandas 3.x` / `plotly 7.x`).

---

## Tech Stack & References

- [FastF1 Documentation](https://docs.fastf1.dev/) — Formula 1 timing, telemetry, and `pick_quicklaps()` API
- [Scikit-Learn Documentation](https://scikit-learn.org/stable/) — `Pipeline`, `ColumnTransformer`, `StratifiedGroupKFold`, and classification metrics
- [Streamlit Documentation](https://docs.streamlit.io/) — Interactive Python dashboard framework (`width="stretch"` layout API)
- [Plotly Python Documentation](https://plotly.com/python/) — Interactive visualizations

---

## Next Steps

- [x] Add `build_dataset.py` to generate a multi-season **pre-race** dataset (`QualiGapToPolePct` + shifted rolling form).
- [ ] Run `build_dataset.py`, retrain on 2022–2024, and evaluate on unseen 2025/2026 races.
- [ ] Add `CalibratedClassifierCV` and SHAP per-driver waterfall explanations.
- [ ] Fit tyre degradation regression per stint/track using delta-to-median lap time.
- [ ] Initialize Git, push to GitHub, add screenshots/GIF of the 4 tabs, and deploy to Streamlit Community Cloud.
