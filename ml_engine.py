"""
ml_engine.py — FastF1 Machine Learning Engine for RACE
======================================================
Integrates the official FastF1 library directly with Scikit-Learn:
  1. FastF1 Session Loading & Telemetry Processing with honest offline fallback flags.
  2. Circuit-relative lap filtering (FastF1 `pick_quicklaps` / 107% threshold).
  3. Multi-Model Supervised Classification (Logistic Regression, Random Forest, Gradient Boosting)
     evaluated with race-grouped validation (`StratifiedGroupKFold` by `Event`).
  4. Honest Linear Regression for Fuel-Corrected Tyre Degradation (no fabricated R² or slopes).
"""

import os
import logging
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import fastf1
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

# Configure FastF1 local cache
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DEFAULT_DATASET_CSV = os.path.join(DATA_DIR, "fastf1_dataset.csv")
DEFAULT_LAPS_CSV = os.path.join(DATA_DIR, "fastf1_laps.csv")
CACHE_DIR = os.path.join(os.path.dirname(__file__), "f1_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
try:
    fastf1.Cache.enable_cache(CACHE_DIR)
except Exception as e:
    logger.warning(f"FastF1 cache enable error: {e}")

# Features for Podium Classification
NUMERIC_FEATURES = [
    "GridPosition",
    "FastestLapTimeSec",
    "Consistency_Std",
    "TopSpeed_ST",
]

CATEGORICAL_FEATURES = [
    "StartingCompound",
]

TARGET_COLUMN = "PodiumFinish"
GROUP_COLUMN = "Event"

# Expanded List of Grand Prix Circuits
GRAND_PRIX_MAPPING = {
    "Bahrain": "Bahrain Grand Prix",
    "Saudi Arabia": "Saudi Arabian Grand Prix",
    "Australia": "Australian Grand Prix",
    "Japan": "Japanese Grand Prix",
    "China": "Chinese Grand Prix",
    "Miami": "Miami Grand Prix",
    "Emilia Romagna (Imola)": "Emilia Romagna Grand Prix",
    "Monaco": "Monaco Grand Prix",
    "Canada": "Canadian Grand Prix",
    "Spain": "Spanish Grand Prix",
    "Austria": "Austrian Grand Prix",
    "Great Britain": "British Grand Prix",
    "Hungary": "Hungarian Grand Prix",
    "Belgium": "Belgian Grand Prix",
    "Netherlands": "Dutch Grand Prix",
    "Italy": "Italian Grand Prix",
    "Azerbaijan": "Azerbaijan Grand Prix",
    "Singapore": "Singapore Grand Prix",
    "United States": "United States Grand Prix",
    "Mexico": "Mexico City Grand Prix",
    "Brazil": "São Paulo Grand Prix",
    "Las Vegas": "Las Vegas Grand Prix",
    "Qatar": "Qatar Grand Prix",
    "Abu Dhabi": "Abu Dhabi Grand Prix",
}


def _filter_quick_laps(laps_df: pd.DataFrame, threshold: float = 1.07) -> pd.DataFrame:
    """
    Filters laps using FastF1's `pick_quicklaps()` when available, or an equivalent
    circuit-relative threshold (<= 107% of the session fastest valid lap) for plain DataFrames.
    """
    if laps_df is None or laps_df.empty:
        return pd.DataFrame()

    if hasattr(laps_df, "pick_quicklaps"):
        try:
            quick = laps_df.pick_quicklaps(threshold=threshold).copy()
            if "LapTimeSec" not in quick.columns and "LapTime" in quick.columns:
                quick["LapTimeSec"] = quick["LapTime"].dt.total_seconds()
            return quick[quick["LapTimeSec"].notna() & (quick["LapTimeSec"] > 0)].copy()
        except Exception as exc:
            logger.debug(f"pick_quicklaps fallback to threshold filter: {exc}")

    df = laps_df.copy()
    if "LapTimeSec" not in df.columns:
        if "LapTime" in df.columns:
            df["LapTimeSec"] = df["LapTime"].dt.total_seconds()
        else:
            return pd.DataFrame()

    positive = df[df["LapTimeSec"].notna() & (df["LapTimeSec"] > 0)].copy()
    if positive.empty:
        return positive

    if GROUP_COLUMN in positive.columns and positive[GROUP_COLUMN].nunique() > 1:
        event_best = positive.groupby(GROUP_COLUMN)["LapTimeSec"].transform("min")
        return positive[positive["LapTimeSec"] <= event_best * threshold].copy()

    best_lap = float(positive["LapTimeSec"].min())
    return positive[positive["LapTimeSec"] <= best_lap * threshold].copy()


def load_fastf1_session(year: int = 2024, grand_prix: str = "Bahrain", session_type: str = "R") -> Dict[str, Any]:
    """
    Loads telemetry and race results directly from FastF1.
    If live loading fails, falls back transparently to bundled cached data without relabeling
    the event name, and sets `is_fallback=True` with `fallback_reason`.
    """
    clean_gp = grand_prix.split(" (")[0]
    is_fallback = False
    fallback_reason = ""

    try:
        session = fastf1.get_session(year, clean_gp, session_type)
        session.load(laps=True, telemetry=False, weather=True, messages=False)
        event_name = session.event["EventName"]
        laps = session.laps.copy()
        results = session.results.copy()
        weather = session.weather_data
    except Exception as exc:
        logger.warning(f"Live FastF1 session load failed ({year} {clean_gp}): {exc}.")
        is_fallback = True
        fallback_reason = f"Live FastF1 load failed for {year} {grand_prix} ({type(exc).__name__})."
        event_name = f"{year} {grand_prix} Grand Prix"
        laps = pd.DataFrame()
        results = pd.DataFrame()
        weather = pd.DataFrame()

    if not laps.empty and "LapTime" in laps.columns:
        laps["LapTimeSec"] = laps["LapTime"].dt.total_seconds()

    driver_rows = []
    if not results.empty:
        session_quick_laps = _filter_quick_laps(laps) if not laps.empty else pd.DataFrame()
        for _, res in results.iterrows():
            abbr = res.get("Abbreviation")
            if pd.isna(abbr) or not abbr:
                continue

            drv_laps = laps[laps["Driver"] == abbr] if not laps.empty else pd.DataFrame()
            clean_laps = (
                session_quick_laps[session_quick_laps["Driver"] == abbr]
                if not session_quick_laps.empty
                else pd.DataFrame()
            )

            fastest = float(clean_laps["LapTimeSec"].min()) if not clean_laps.empty else np.nan
            avg_lap = float(clean_laps["LapTimeSec"].mean()) if not clean_laps.empty else np.nan
            std_lap = float(clean_laps["LapTimeSec"].std()) if len(clean_laps) > 1 else np.nan
            top_speed = (
                float(drv_laps["SpeedST"].max())
                if not drv_laps.empty and "SpeedST" in drv_laps.columns and drv_laps["SpeedST"].notna().any()
                else np.nan
            )

            lap_1 = drv_laps[drv_laps["LapNumber"] == 1] if not drv_laps.empty else pd.DataFrame()
            start_comp = (
                lap_1["Compound"].iloc[0]
                if not lap_1.empty and pd.notna(lap_1["Compound"].iloc[0])
                else "UNKNOWN"
            )
            if start_comp not in ["SOFT", "MEDIUM", "HARD"]:
                start_comp = "UNKNOWN"

            grid = res.get("GridPosition", np.nan)
            pos = res.get("Position", np.nan)
            if pd.isna(grid) or grid == 0 or pd.isna(pos):
                continue

            headshot = res.get("HeadshotUrl", "")
            if pd.isna(headshot):
                headshot = ""

            driver_rows.append({
                "Season": year,
                "Event": event_name,
                "Driver": res.get("FullName", abbr),
                "DriverCode": abbr,
                "Team": res.get("TeamName", "Unknown"),
                "HeadshotUrl": str(headshot).strip(),
                "GridPosition": int(grid),
                "FinalPosition": int(pos),
                "Points": float(res.get("Points", 0.0)),
                "Status": str(res.get("Status", "Finished")),
                "FastestLapTimeSec": round(fastest, 3) if pd.notna(fastest) else np.nan,
                "AvgLapTimeSec": round(avg_lap, 3) if pd.notna(avg_lap) else np.nan,
                "Consistency_Std": round(std_lap, 3) if pd.notna(std_lap) else np.nan,
                "TopSpeed_ST": round(top_speed, 1) if pd.notna(top_speed) else np.nan,
                "StartingCompound": start_comp,
                "TotalLaps": len(drv_laps),
                "PodiumFinish": 1 if (int(pos) <= 3 and str(res.get("Status", "")) != "Disqualified") else 0,
            })

    # If live data could not be loaded, try exact match in bundled CSV before falling back to Bahrain.
    is_exact_bundled = False
    if not driver_rows:
        is_fallback = True
        if not fallback_reason:
            fallback_reason = f"No driver results returned for {year} {grand_prix}."
        if os.path.exists(DEFAULT_DATASET_CSV):
            df_all = pd.read_csv(DEFAULT_DATASET_CSV)
            expected_event = GRAND_PRIX_MAPPING.get(grand_prix, f"{clean_gp} Grand Prix")
            exact = df_all[(df_all["Season"] == year) & (df_all["Event"] == expected_event)]
            if not exact.empty:
                target_event = expected_event
                drivers_df = exact.copy()
                is_exact_bundled = True
                fallback_reason = f"Using bundled offline dataset for {year} {target_event} (live FastF1 API unavailable)."
            else:
                target_event = str(df_all["Event"].iloc[0])
                drivers_df = df_all[df_all["Event"] == target_event].copy()
            if "HeadshotUrl" not in drivers_df.columns:
                drivers_df["HeadshotUrl"] = ""
            event_name = target_event
            year = int(drivers_df["Season"].iloc[0])
            if os.path.exists(DEFAULT_LAPS_CSV):
                all_laps = pd.read_csv(DEFAULT_LAPS_CSV)
                laps = all_laps[all_laps["Event"] == target_event].copy()
        else:
            drivers_df = pd.DataFrame()
    else:
        drivers_df = pd.DataFrame(driver_rows)

    return {
        "year": year,
        "event_name": event_name,
        "session_name": "Race",
        "drivers_df": drivers_df,
        "laps_df": laps,
        "weather": weather,
        "is_fallback": is_fallback,
        "is_exact_bundled": is_exact_bundled,
        "fallback_reason": fallback_reason,
    }


def get_preprocessor() -> ColumnTransformer:
    """Standard Scikit-Learn ColumnTransformer for FastF1 feature matrix."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def _clean_training_df(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Loads fallback CSV when df is absent/too small and drops rows missing required features."""
    if df is None or len(df) < 30:
        if os.path.exists(DEFAULT_DATASET_CSV):
            df = pd.read_csv(DEFAULT_DATASET_CSV)
        else:
            raise ValueError(f"Training dataset not found at {DEFAULT_DATASET_CSV} and insufficient dataframe passed.")

    required = NUMERIC_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN]
    return df.dropna(subset=required).copy()


def train_podium_models(df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """
    Trains and benchmarks 3 Scikit-Learn classifiers on FastF1 race data:
      1. Logistic Regression (Linear baseline)
      2. Random Forest Classifier (Bagging ensemble)
      3. Gradient Boosting Classifier (Boosting ensemble)

    Uses `StratifiedGroupKFold` grouped by `Event` when multiple races are present so that
    no race appears in both train and test folds. Also reports PR-AUC and Log Loss alongside
    ROC-AUC to account for podium class imbalance (~15% positive).
    """
    data = _clean_training_df(df)
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = data[TARGET_COLUMN].astype(int).copy()

    use_groups = GROUP_COLUMN in data.columns and data[GROUP_COLUMN].nunique() >= 3
    if use_groups:
        groups = data[GROUP_COLUMN].copy()
        n_splits = min(5, int(groups.nunique()))
        sgkf = StratifiedGroupKFold(n_splits=n_splits)
        splits = list(sgkf.split(X, y, groups))
        train_idx, test_idx = splits[0]
        split_strategy = f"StratifiedGroupKFold ({n_splits} folds by Event)"
        test_events = sorted(groups.iloc[test_idx].unique().tolist())
    else:
        indices = np.arange(len(data))
        train_idx, test_idx = train_test_split(
            indices,
            test_size=0.20,
            random_state=42,
            stratify=y if y.value_counts().min() >= 2 else None,
        )
        splits = [(train_idx, test_idx)]
        split_strategy = "Random Stratified Split (single/few events)"
        test_events = []

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    models_config = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=80, max_depth=3, learning_rate=0.1, random_state=42
        ),
    }

    results: Dict[str, Any] = {
        "models": {},
        "metrics": {},
        "confusion_matrices": {},
        "roc_curves": {},
        "feature_importances": {},
        "best_model_name": "",
        "split_strategy": split_strategy,
        "test_events": test_events,
    }

    best_score = -1.0

    for name, clf in models_config.items():
        # Cross-validated metrics across all race-grouped folds
        cv_aucs: List[float] = []
        cv_pr_aucs: List[float] = []
        cv_losses: List[float] = []
        for f_train, f_test in splits:
            fold_pipe = Pipeline(steps=[
                ("preprocessor", get_preprocessor()),
                ("classifier", _clone_model(name)),
            ])
            fold_pipe.fit(X.iloc[f_train], y.iloc[f_train])
            fold_prob = fold_pipe.predict_proba(X.iloc[f_test])[:, 1]
            if y.iloc[f_test].nunique() == 2:
                cv_aucs.append(float(roc_auc_score(y.iloc[f_test], fold_prob)))
                cv_pr_aucs.append(float(average_precision_score(y.iloc[f_test], fold_prob)))
                cv_losses.append(float(log_loss(y.iloc[f_test], fold_prob, labels=[0, 1])))

        # Primary holdout fold model
        pipe = Pipeline(steps=[
            ("preprocessor", get_preprocessor()),
            ("classifier", clf),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob) if y_test.nunique() == 2 else 0.0
        pr_auc = average_precision_score(y_test, y_prob) if y_test.nunique() == 2 else 0.0
        loss = log_loss(y_test, y_prob, labels=[0, 1])
        fpr, tpr, _ = roc_curve(y_test, y_prob) if y_test.nunique() == 2 else (np.array([0, 1]), np.array([0, 1]), None)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        mean_cv_auc = float(np.mean(cv_aucs)) if cv_aucs else float(auc)
        mean_cv_pr = float(np.mean(cv_pr_aucs)) if cv_pr_aucs else float(pr_auc)
        mean_cv_loss = float(np.mean(cv_losses)) if cv_losses else float(loss)

        results["models"][name] = pipe
        results["metrics"][name] = {
            "Accuracy": round(float(acc), 4),
            "Precision": round(float(prec), 4),
            "Recall": round(float(rec), 4),
            "F1-Score": round(float(f1), 4),
            "ROC-AUC": round(float(auc), 4),
            "PR-AUC": round(float(pr_auc), 4),
            "Log Loss": round(float(loss), 4),
            "CV ROC-AUC": round(mean_cv_auc, 4),
            "CV PR-AUC": round(mean_cv_pr, 4),
            "CV Log Loss": round(mean_cv_loss, 4),
            "TrainingSamples": int(len(X_train)),
            "TestSamples": int(len(X_test)),
        }
        results["confusion_matrices"][name] = cm
        results["roc_curves"][name] = {
            "fpr": [float(x) for x in fpr],
            "tpr": [float(x) for x in tpr],
            "auc": round(float(auc), 4),
        }

        if mean_cv_auc > best_score:
            best_score = mean_cv_auc
            results["best_model_name"] = name

    # Feature Importances from Random Forest
    rf_clf = results["models"]["Random Forest"].named_steps["classifier"]
    preproc = results["models"]["Random Forest"].named_steps["preprocessor"]
    cat_enc = preproc.named_transformers_["cat"]
    cat_names = list(cat_enc.get_feature_names_out(CATEGORICAL_FEATURES))
    feature_names = NUMERIC_FEATURES + cat_names

    feat_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": rf_clf.feature_importances_,
    }).sort_values(by="Importance", ascending=False)
    results["feature_importances"]["Random Forest"] = feat_df

    return results


def _clone_model(name: str):
    """Returns a fresh estimator instance matching `models_config`."""
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, random_state=42)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    return GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.1, random_state=42)


def compare_all_models_on_input(input_df: pd.DataFrame, models_dict: Dict[str, Pipeline]) -> Dict[str, float]:
    """Runs inference across all 3 trained models for the exact same input parameters."""
    comparisons = {}
    for name, pipe in models_dict.items():
        prob = float(pipe.predict_proba(input_df)[0, 1]) * 100.0
        comparisons[name] = round(prob, 1)
    return comparisons


def generate_grid_sensitivity_curves(models_dict: Dict[str, Pipeline], base_input: Dict[str, Any]) -> pd.DataFrame:
    """Evaluates how each model behaves as Starting Grid Position varies from P1 to P20."""
    curve_data = []
    for g_pos in range(1, 21):
        row = base_input.copy()
        row["GridPosition"] = g_pos
        row_df = pd.DataFrame([row])

        entry = {"GridPosition": int(g_pos)}
        for name, pipe in models_dict.items():
            prob = float(pipe.predict_proba(row_df)[0, 1]) * 100.0
            entry[name] = round(prob, 1)
        curve_data.append(entry)

    return pd.DataFrame(curve_data)


def predict_fastf1_podium_probabilities(grid_df: pd.DataFrame, pipeline: Pipeline) -> pd.DataFrame:
    """Predicts podium finish probability for a given starting grid dataframe."""
    clean = grid_df.dropna(subset=NUMERIC_FEATURES + CATEGORICAL_FEATURES).copy()
    if clean.empty:
        return clean
    X_input = clean[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    probs = pipeline.predict_proba(X_input)[:, 1]

    res = clean.copy()
    res["PodiumProbability"] = np.round(probs * 100.0, 1)
    res = res.sort_values(by="PodiumProbability", ascending=False).reset_index(drop=True)
    res["PredictedFinishRank"] = range(1, len(res) + 1)
    return res


def fit_fastf1_tyre_regression(laps_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """
    Fits Scikit-Learn LinearRegression models directly on FastF1 laps using circuit-relative
    quick-lap filtering (`pick_quicklaps` / 107% threshold).

    Reports true fitted slope, intercept, R², and sample count. When a compound has fewer
    than 10 valid laps, marks `insufficient_data=True` instead of fabricating metrics.
    """
    models: Dict[str, Any] = {}
    if laps_df is None or laps_df.empty:
        if os.path.exists(DEFAULT_LAPS_CSV):
            laps_df = pd.read_csv(DEFAULT_LAPS_CSV)
        else:
            return models

    quick = _filter_quick_laps(laps_df)
    if quick.empty:
        for compound in ["SOFT", "MEDIUM", "HARD"]:
            models[compound] = {"insufficient_data": True, "sample_count": 0}
        return models

    valid = quick[
        (quick["Compound"].isin(["SOFT", "MEDIUM", "HARD"])) &
        (quick["TyreLife"].notna())
    ].copy()

    lap_num = valid["LapNumber"] if "LapNumber" in valid.columns else valid["TyreLife"]
    max_lap = float(lap_num.max()) if not lap_num.dropna().empty else 57.0
    valid["FuelCorrectedPace"] = valid["LapTimeSec"] + (0.050 * (max_lap - lap_num.fillna(max_lap / 2.0)))

    for compound in ["SOFT", "MEDIUM", "HARD"]:
        sub = valid[valid["Compound"] == compound]
        if len(sub) < 10:
            models[compound] = {
                "insufficient_data": True,
                "sample_count": int(len(sub)),
            }
            continue

        X = sub[["TyreLife"]].values
        y = sub["FuelCorrectedPace"].values

        lr = LinearRegression()
        lr.fit(X, y)
        slope = float(lr.coef_[0])
        intercept = float(lr.intercept_)
        r2 = float(lr.score(X, y))

        tyre_min = int(sub["TyreLife"].min())
        tyre_max = int(sub["TyreLife"].max())
        tyre_range = np.linspace(tyre_min, max(tyre_min + 1, tyre_max), 25).reshape(-1, 1)
        fitted_line = intercept + slope * tyre_range

        models[compound] = {
            "insufficient_data": False,
            "sample_count": int(len(sub)),
            "model": lr,
            "slope": round(slope, 4),
            "intercept": round(intercept, 3),
            "r2": round(r2, 4),
            "laps": sub["TyreLife"].head(150).tolist(),
            "lap_times": sub["FuelCorrectedPace"].head(150).tolist(),
            "fitted_x": tyre_range.flatten().tolist(),
            "fitted_line": fitted_line.flatten().tolist(),
        }

    return models
