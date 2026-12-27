"""
build_dataset.py — Build a True Pre-Race F1 Dataset via FastF1
==============================================================
Creates `data/f1_prerace_dataset.csv` using ONLY information available BEFORE
lights out (zero post-race telemetry leakage):
  - GridPosition
  - QualiGapToPolePct (circuit-normalized % gap to pole position)
  - DriverRollingPts_3 / DriverRollingFinish_3 (shifted by 1 race)
  - TeamRollingPts_3 (shifted by 1 race)

Usage:
    python build_dataset.py --years 2022 2023 2024 2025
    python build_dataset.py --years 2024 --max-events 8
"""

import argparse
import logging
import os
from typing import List

import fastf1
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "f1_cache")
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_CSV = os.path.join(DATA_DIR, "f1_prerace_dataset.csv")

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
fastf1.Cache.enable_cache(CACHE_DIR)


def _get_quali_gaps(year: int, event_name: str) -> pd.DataFrame:
    """Returns per-driver qualifying gap to pole (%) for a given Grand Prix."""
    try:
        q = fastf1.get_session(year, event_name, "Q")
        q.load(laps=False, telemetry=False, weather=False, messages=False)
        res = q.results.copy()
    except Exception as exc:
        logger.warning(f"Skipping qualifying for {year} {event_name}: {exc}")
        return pd.DataFrame(columns=["DriverCode", "QualiGapToPolePct"])

    best_times = []
    for _, row in res.iterrows():
        times = [row.get("Q3"), row.get("Q2"), row.get("Q1")]
        valid = [t.total_seconds() for t in times if pd.notna(t)]
        best_times.append(min(valid) if valid else np.nan)

    res["BestQualiSec"] = best_times
    pole_time = res["BestQualiSec"].min()
    if pd.isna(pole_time) or pole_time <= 0:
        return pd.DataFrame(columns=["DriverCode", "QualiGapToPolePct"])

    res["QualiGapToPolePct"] = ((res["BestQualiSec"] - pole_time) / pole_time) * 100.0
    return res[["Abbreviation", "QualiGapToPolePct"]].rename(columns={"Abbreviation": "DriverCode"})


def build_prerace_dataset(years: List[int], max_events: int | None = None) -> pd.DataFrame:
    """Downloads race + qualifying results and computes strictly shifted rolling form features."""
    rows = []

    for year in years:
        try:
            schedule = fastf1.get_event_schedule(year, include_testing=False)
        except Exception as exc:
            logger.warning(f"Could not fetch {year} schedule: {exc}")
            continue

        if max_events is not None:
            schedule = schedule.head(max_events)

        for _, event in schedule.iterrows():
            event_name = str(event["EventName"])
            round_num = int(event["RoundNumber"])
            logger.info(f"Loading {year} Round {round_num}: {event_name}")

            try:
                race = fastf1.get_session(year, event_name, "R")
                race.load(laps=False, telemetry=False, weather=False, messages=False)
                results = race.results.copy()
            except Exception as exc:
                logger.warning(f"Skipping race {year} {event_name}: {exc}")
                continue

            if results.empty:
                continue

            quali_df = _get_quali_gaps(year, event_name)
            for _, res in results.iterrows():
                abbr = res.get("Abbreviation")
                grid = res.get("GridPosition", np.nan)
                pos = res.get("Position", np.nan)
                if pd.isna(abbr) or pd.isna(grid) or grid == 0 or pd.isna(pos):
                    continue

                gap_match = quali_df.loc[quali_df["DriverCode"] == abbr, "QualiGapToPolePct"]
                quali_gap = float(gap_match.iloc[0]) if not gap_match.empty else np.nan

                rows.append({
                    "Season": year,
                    "Round": round_num,
                    "Event": f"{year} {event_name}",
                    "Driver": str(res.get("FullName", abbr)),
                    "DriverCode": str(abbr),
                    "Team": str(res.get("TeamName", "Unknown")),
                    "GridPosition": int(grid),
                    "QualiGapToPolePct": round(quali_gap, 4) if pd.notna(quali_gap) else np.nan,
                    "FinalPosition": int(pos),
                    "Points": float(res.get("Points", 0.0)),
                    "Status": str(res.get("Status", "Finished")),
                    "PodiumFinish": 1 if (int(pos) <= 3 and str(res.get("Status", "")) != "Disqualified") else 0,
                })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values(["Season", "Round", "DriverCode"]).reset_index(drop=True)

    # Strictly shifted rolling form (uses ONLY prior races — zero current-race leakage)
    df["DriverRollingPts_3"] = (
        df.groupby("DriverCode")["Points"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )
    df["DriverRollingFinish_3"] = (
        df.groupby("DriverCode")["FinalPosition"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )
    team_race_pts = df.groupby(["Season", "Round", "Team"], as_index=False)["Points"].sum()
    team_race_pts = team_race_pts.sort_values(["Season", "Round", "Team"])
    team_race_pts["TeamRollingPts_3"] = (
        team_race_pts.groupby("Team")["Points"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    )
    df = df.merge(team_race_pts[["Season", "Round", "Team", "TeamRollingPts_3"]], on=["Season", "Round", "Team"], how="left")

    return df


def main():
    parser = argparse.ArgumentParser(description="Build a leakage-free pre-race F1 dataset using FastF1.")
    parser.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025], help="Seasons to download.")
    parser.add_argument("--max-events", type=int, default=None, help="Optional max races per season.")
    args = parser.parse_args()

    df = build_prerace_dataset(args.years, max_events=args.max_events)
    if df.empty:
        logger.error("No data collected. Check internet connection or year arguments.")
        return

    df.to_csv(OUTPUT_CSV, index=False)
    logger.info(f"Saved {len(df)} pre-race entries across {df['Event'].nunique()} races to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
