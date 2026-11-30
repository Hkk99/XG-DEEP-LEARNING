"""Step 1: load StatsBomb open-data shots into one tidy table, then make match-level splits.

Run from the project root:
    python -m src.data            # download (cached), build data/shots.parquet, make splits
    python -m src.data --summary  # only print shot counts and goal rates

Output
    data/shots.parquet  one row per shot: shot info, freeze frame (list of players),
                        label `goal`, and StatsBomb's own xG for reference.
    data/splits.json    match_ids for train / val / test, for men's and women's data.

Filters (from the build plan)
    - shot events only; goal = 1 when the outcome is "Goal"
    - penalties removed
    - shots with no freeze frame dropped
"""
from __future__ import annotations

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from statsbombpy import sb

from src.utils import DATA_DIR

EVENTS_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/events/{}.json"
RAW_DIR = DATA_DIR / "raw_shots"          # cache: one small JSON of shot events per match
SHOTS_PATH = DATA_DIR / "shots.parquet"
SPLITS_PATH = DATA_DIR / "splits.json"

# (competition_id, season_id) pairs from sb.competitions().
# Men's: train / val / test.  Women's: held out for the transfer test.
COMPETITIONS = {
    "men": [
        # La Liga 2004/05 - 2020/21 (Barcelona matches only)
        *[(11, s) for s in [37, 38, 39, 40, 41, 21, 22, 23, 24, 25, 26, 27, 2, 1, 4, 42, 90]],
        (2, 27),     # Premier League 2015/16 (full season)
        (43, 3),     # FIFA World Cup 2018
        (43, 106),   # FIFA World Cup 2022
        (55, 43),    # UEFA Euro 2020
        (55, 282),   # UEFA Euro 2024
    ],
    "women": [
        (37, 4), (37, 42), (37, 90), (37, 281),  # FA WSL 2018/19, 19/20, 20/21, 23/24
        (72, 30), (72, 107),                     # Women's World Cup 2019, 2023
        (53, 106), (53, 315),                    # Women's Euro 2022, 2025
        (131, 281),                              # Serie A Women 2023/24
    ],
}


# ---------------------------------------------------------------- download

def list_matches() -> pd.DataFrame:
    """One row per match: match_id, group (men/women), competition, season."""
    comps = sb.competitions()
    rows = []
    for group, pairs in COMPETITIONS.items():
        for comp_id, season_id in pairs:
            info = comps[(comps.competition_id == comp_id) & (comps.season_id == season_id)].iloc[0]
            matches = sb.matches(competition_id=comp_id, season_id=season_id)
            for mid in matches["match_id"]:
                rows.append({
                    "match_id": int(mid),
                    "group": group,
                    "competition": info.competition_name,
                    "season": info.season_name,
                })
    return pd.DataFrame(rows).drop_duplicates("match_id")


def fetch_match_shots(match_id: int, retries: int = 3) -> list[dict]:
    """Shot events of one match, cached in data/raw_shots/<match_id>.json."""
    cache = RAW_DIR / f"{match_id}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    for attempt in range(retries):
        try:
            r = requests.get(EVENTS_URL.format(match_id), timeout=60)
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == retries - 1:
                raise
    shots = [e for e in r.json() if e["type"]["name"] == "Shot"]
    cache.write_text(json.dumps(shots), encoding="utf-8")
    return shots


def download_all(match_ids: list[int], workers: int = 16) -> dict[int, list[dict]]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fetch_match_shots, m): m for m in match_ids}
        for i, fut in enumerate(as_completed(futures), 1):
            out[futures[fut]] = fut.result()
            if i % 100 == 0 or i == len(match_ids):
                print(f"  {i}/{len(match_ids)} matches")
    return out


# ---------------------------------------------------------------- parse

def parse_shot(e: dict) -> dict:
    """Flatten one raw StatsBomb shot event into a row."""
    s = e["shot"]
    frame = [
        {
            "x": float(p["location"][0]),
            "y": float(p["location"][1]),
            "teammate": bool(p["teammate"]),
            "keeper": p["position"]["name"] == "Goalkeeper",
        }
        for p in s.get("freeze_frame", [])
    ]
    end = s.get("end_location", [None, None, None])
    return {
        "shot_id": e["id"],
        "team": e["team"]["name"],
        "player": e["player"]["name"],
        "period": e["period"],
        "minute": e["minute"],
        "x": float(e["location"][0]),
        "y": float(e["location"][1]),
        "end_x": end[0],
        "end_y": end[1],
        "shot_type": s["type"]["name"],
        "body_part": s["body_part"]["name"],
        "technique": s["technique"]["name"],
        "play_pattern": e["play_pattern"]["name"],
        "under_pressure": bool(e.get("under_pressure", False)),
        "first_time": bool(s.get("first_time", False)),
        "outcome": s["outcome"]["name"],
        "goal": int(s["outcome"]["name"] == "Goal"),
        "statsbomb_xg": s.get("statsbomb_xg"),
        "freeze_frame": frame,
        "n_players": len(frame),
    }


def build_shots(matches: pd.DataFrame, raw: dict[int, list[dict]]) -> pd.DataFrame:
    rows = []
    for m in matches.itertuples(index=False):
        for e in raw[m.match_id]:
            rows.append({"match_id": m.match_id, "group": m.group,
                         "competition": m.competition, "season": m.season, **parse_shot(e)})
    df = pd.DataFrame(rows)

    n0 = len(df)
    df = df[df.shot_type != "Penalty"]
    n1 = len(df)
    df = df[df.n_players > 0]
    n2 = len(df)
    print(f"shots: {n0}  -> no penalties: {n1}  -> with freeze frame: {n2}")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- splits

def make_splits(shots: pd.DataFrame, seed: int = 42,
                fractions=(0.70, 0.15, 0.15)) -> dict:
    """Split match_ids (never shots) into train / val / test, separately per group.

    Matches are shuffled and cut within each competition-season, so every split
    gets the same mix of competitions.
    """
    rng = random.Random(seed)
    splits = {}
    for group, gdf in shots.groupby("group"):
        parts = {"train": [], "val": [], "test": []}
        for _, cdf in gdf.groupby(["competition", "season"]):
            ids = sorted(cdf.match_id.unique().tolist())
            rng.shuffle(ids)
            n_train = round(fractions[0] * len(ids))
            n_val = round(fractions[1] * len(ids))
            parts["train"] += ids[:n_train]
            parts["val"] += ids[n_train:n_train + n_val]
            parts["test"] += ids[n_train + n_val:]
        splits[group] = {k: sorted(v) for k, v in parts.items()}
    splits["seed"] = seed
    return splits


def load_splits(path: Path = SPLITS_PATH) -> dict:
    return json.loads(path.read_text())


def add_split_column(shots: pd.DataFrame, splits: dict) -> pd.DataFrame:
    lookup = {mid: name for group in ("men", "women")
              for name, ids in splits[group].items() for mid in ids}
    return shots.assign(split=shots.match_id.map(lookup))


def load_shots(path: Path = SHOTS_PATH) -> pd.DataFrame:
    """shots.parquet with a `split` column added from splits.json."""
    return add_split_column(pd.read_parquet(path), load_splits())


# ---------------------------------------------------------------- summary

def summary(shots: pd.DataFrame) -> None:
    """Shot count and goal rate per split and per competition."""
    agg = dict(matches=("match_id", "nunique"), shots=("goal", "size"), goal_rate=("goal", "mean"))
    pd.set_option("display.width", 120)
    print("\nPer split")
    print(shots.groupby(["group", "split"]).agg(**agg).round(3).to_string())
    print("\nPer competition")
    print(shots.groupby(["group", "competition"]).agg(**agg).round(3).to_string())
    print(f"\nTotal: {len(shots)} shots, goal rate {shots.goal.mean():.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", action="store_true", help="only print the summary")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.summary:
        print("Listing matches...")
        matches = list_matches()
        print(f"{len(matches)} matches "
              f"({(matches.group == 'men').sum()} men's, {(matches.group == 'women').sum()} women's)")
        print("Downloading shot events (cached in data/raw_shots)...")
        raw = download_all(matches.match_id.tolist())
        shots = build_shots(matches, raw)
        shots.to_parquet(SHOTS_PATH, index=False)
        SPLITS_PATH.write_text(json.dumps(make_splits(shots, seed=args.seed)))
        print(f"Saved {SHOTS_PATH.name} and {SPLITS_PATH.name}")

    summary(load_shots())


if __name__ == "__main__":
    main()
