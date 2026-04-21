from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

RNG = np.random.default_rng(2026)

VENUE_POOL = [
    {"name": "Wankhede Stadium", "pitch_type": "balanced", "dew_prone": 0.85, "base_temp": 30.0, "base_humidity": 0.72},
    {"name": "M. A. Chidambaram Stadium, Chepauk", "pitch_type": "spin", "dew_prone": 0.55, "base_temp": 33.0, "base_humidity": 0.66},
    {"name": "Eden Gardens", "pitch_type": "balanced", "dew_prone": 0.70, "base_temp": 31.0, "base_humidity": 0.74},
    {"name": "M Chinnaswamy Stadium", "pitch_type": "pace", "dew_prone": 0.45, "base_temp": 29.0, "base_humidity": 0.58},
    {"name": "Rajiv Gandhi International Stadium", "pitch_type": "balanced", "dew_prone": 0.60, "base_temp": 31.0, "base_humidity": 0.61},
    {"name": "Sawai Mansingh Stadium", "pitch_type": "spin", "dew_prone": 0.35, "base_temp": 34.0, "base_humidity": 0.42},
    {"name": "Arun Jaitley Stadium", "pitch_type": "balanced", "dew_prone": 0.50, "base_temp": 34.0, "base_humidity": 0.50},
    {"name": "Punjab Cricket Association Stadium", "pitch_type": "pace", "dew_prone": 0.45, "base_temp": 30.0, "base_humidity": 0.54},
    {"name": "Narendra Modi Stadium", "pitch_type": "balanced", "dew_prone": 0.40, "base_temp": 35.0, "base_humidity": 0.48},
    {"name": "Ekana Cricket Stadium", "pitch_type": "spin", "dew_prone": 0.35, "base_temp": 33.0, "base_humidity": 0.46},
]


def sample_match_context() -> Dict[str, float | str | int]:
    venue = VENUE_POOL[int(RNG.integers(0, len(VENUE_POOL)))]
    month = int(RNG.choice([3, 4, 5]))
    month_heat_bump = {3: 0.0, 4: 1.0, 5: 1.8}[month]
    month_humidity_shift = {3: -0.03, 4: 0.0, 5: 0.04}[month]

    temp_c = float(venue["base_temp"]) + month_heat_bump
    humidity = max(0.20, min(0.95, float(venue["base_humidity"]) + month_humidity_shift))
    dew_index = max(0.0, min(1.0, humidity * float(venue["dew_prone"])))
    pitch_bonus = {"pace": 0.04, "balanced": 0.0, "spin": -0.03}.get(str(venue["pitch_type"]), 0.0)
    batting_friendly = max(0.0, min(1.0, 0.45 + pitch_bonus + (temp_c - 30.0) * 0.01 - (humidity - 0.6) * 0.08))

    return {
        "pitch_type": str(venue["pitch_type"]),
        "dew_index": dew_index,
        "batting_friendly": batting_friendly,
    }


def team_pitch_win_rate(profile_row: pd.Series, pitch_type: str) -> float:
    if pitch_type == "spin":
        return float(profile_row["pitch_win_rate_spin"])
    if pitch_type == "pace":
        return float(profile_row["pitch_win_rate_pace"])
    return float(profile_row["pitch_win_rate_balanced"])


def all_pair_fixtures(teams: List[str]) -> List[Tuple[str, str]]:
    fixtures: List[Tuple[str, str]] = []
    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            fixtures.append((teams[i], teams[j]))
    return fixtures


def build_match_features(
    team_a: str,
    team_b: str,
    profiles: pd.DataFrame,
    h2h_lookup: Dict[Tuple[str, str], float],
) -> Dict[str, float]:
    row_a = profiles.loc[profiles["team"] == team_a].iloc[0]
    row_b = profiles.loc[profiles["team"] == team_b].iloc[0]
    context = sample_match_context()

    h2h_a = h2h_lookup.get((team_a, team_b), 0.5)
    toss_won_by_a = 1 if RNG.random() < 0.5 else 0
    toss_decision_field = 1 if RNG.random() < 0.55 else 0
    a_expected_to_chase = 1 if (toss_won_by_a == 1 and toss_decision_field == 1) or (toss_won_by_a == 0 and toss_decision_field == 0) else 0

    pitch_type = str(context["pitch_type"])
    a_pitch_rate = team_pitch_win_rate(row_a, pitch_type)
    b_pitch_rate = team_pitch_win_rate(row_b, pitch_type)
    chase_skill_diff = float(row_a["chase_win_rate"] - row_b["chase_win_rate"])
    dew_index = float(context["dew_index"])

    x: Dict[str, float] = {
        "feat_diff_win_rate_all": float(row_a["win_rate_all"] - row_b["win_rate_all"]),
        "feat_diff_win_rate_recent": float(row_a["win_rate_recent"] - row_b["win_rate_recent"]),
        "feat_diff_elo": float((row_a["elo"] - row_b["elo"]) / 400.0),
        "feat_h2h_a_win_rate": float(h2h_a),
        "feat_toss_won_by_a": toss_won_by_a,
        "feat_toss_decision_field": toss_decision_field,
        "feat_diff_venue_win_rate": float(row_a["venue_win_rate"] - row_b["venue_win_rate"]),
        "feat_diff_xi_continuity_recent": float(
            row_a["xi_continuity_recent"] - row_b["xi_continuity_recent"]
        ),
        "feat_diff_availability_recent": float(
            row_a["availability_recent"] - row_b["availability_recent"]
        ),
        "feat_diff_expected_xi_bat_form": float(
            row_a["expected_xi_bat_form"] - row_b["expected_xi_bat_form"]
        ),
        "feat_diff_expected_xi_bowl_form": float(
            row_a["expected_xi_bowl_form"] - row_b["expected_xi_bowl_form"]
        ),
        "feat_diff_expected_xi_experience": float(
            row_a["expected_xi_experience"] - row_b["expected_xi_experience"]
        ),
        "feat_diff_injury_risk_proxy": float(
            row_a["injury_risk_proxy_recent"] - row_b["injury_risk_proxy_recent"]
        ),
        "feat_diff_pp_rr_recent": float(row_a["pp_rr_recent"] - row_b["pp_rr_recent"]),
        "feat_diff_death_rr_recent": float(row_a["death_rr_recent"] - row_b["death_rr_recent"]),
        "feat_diff_offseason_stability": float(
            row_a["offseason_stability"] - row_b["offseason_stability"]
        ),
        "feat_diff_pitch_type_win_rate": float(a_pitch_rate - b_pitch_rate),
        "feat_diff_chase_win_rate": chase_skill_diff,
        "feat_weather_dew_index": dew_index,
        "feat_weather_batting_friendly": float(context["batting_friendly"]),
        "feat_a_expected_to_chase": a_expected_to_chase,
        "feat_weather_chase_interaction": (1.0 if a_expected_to_chase == 1 else -1.0)
        * dew_index
        * chase_skill_diff,
        "feat_match_index_norm": float(RNG.uniform(0.05, 0.95)),
    }
    return x


def precompute_pair_probs(
    model_payload: Dict,
    profiles: pd.DataFrame,
    h2h_lookup: Dict[Tuple[str, str], float],
) -> Dict[Tuple[str, str], float]:
    feature_cols = model_payload["feature_cols"]
    teams = sorted(profiles["team"].tolist())
    fixtures = all_pair_fixtures(teams)

    rows = []
    for team_a, team_b in fixtures:
        features = build_match_features(team_a, team_b, profiles, h2h_lookup)
        rows.append(features)

    frame = pd.DataFrame(rows)[feature_cols]
    if model_payload.get("model_type") == "weighted_ensemble":
        probs = np.zeros(len(frame), dtype=float)
        order = model_payload["ensemble_order"]
        weights = model_payload["ensemble_weights"]
        models = model_payload["models"]
        for name, weight in zip(order, weights):
            probs += float(weight) * models[name].predict_proba(frame)[:, 1]
    else:
        probs = model_payload["model"].predict_proba(frame)[:, 1]

    pair_probs: Dict[Tuple[str, str], float] = {}
    for (team_a, team_b), prob_a in zip(fixtures, probs):
        pair_probs[(team_a, team_b)] = float(prob_a)
    return pair_probs


def pick_winner(team_a: str, team_b: str, pair_probs: Dict[Tuple[str, str], float]) -> str:
    if (team_a, team_b) in pair_probs:
        prob_a_win = pair_probs[(team_a, team_b)]
    else:
        prob_a_win = 1.0 - pair_probs[(team_b, team_a)]
    return team_a if RNG.random() < prob_a_win else team_b


def run_playoffs(points_table: pd.DataFrame, pair_probs: Dict[Tuple[str, str], float]) -> str:
    ordered = points_table.sort_values(
        by=["points", "nrr_proxy"], ascending=[False, False]
    ).reset_index(drop=True)

    top1, top2, top3, top4 = ordered.loc[0, "team"], ordered.loc[1, "team"], ordered.loc[2, "team"], ordered.loc[3, "team"]

    q1_winner = pick_winner(top1, top2, pair_probs)
    q1_loser = top2 if q1_winner == top1 else top1

    elim_winner = pick_winner(top3, top4, pair_probs)
    q2_winner = pick_winner(q1_loser, elim_winner, pair_probs)

    champion = pick_winner(q1_winner, q2_winner, pair_probs)
    return champion


def simulate_season(profiles: pd.DataFrame, pair_probs: Dict[Tuple[str, str], float]) -> str:
    teams = sorted(profiles["team"].tolist())
    fixtures = all_pair_fixtures(teams)

    points = {team: 0 for team in teams}
    nrr_proxy = {team: 0.0 for team in teams}

    for team_a, team_b in fixtures:
        winner = pick_winner(team_a, team_b, pair_probs)
        loser = team_b if winner == team_a else team_a

        points[winner] += 2
        nrr_proxy[winner] += float(RNG.normal(0.2, 0.25))
        nrr_proxy[loser] += float(RNG.normal(-0.2, 0.25))

    table = pd.DataFrame(
        {
            "team": list(points.keys()),
            "points": [points[t] for t in points],
            "nrr_proxy": [nrr_proxy[t] for t in nrr_proxy],
        }
    )

    return run_playoffs(table, pair_probs)


def main(simulations: int) -> None:
    root = Path(__file__).resolve().parents[1]
    model_path = root / "models" / "match_outcome_model.joblib"
    profiles_path = root / "data" / "ipl_team_profiles_2026_real.csv"
    h2h_path = root / "data" / "ipl_h2h_real_2025.csv"
    output_path = root / "outputs" / "ipl_2026_winner_probabilities.csv"

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run src/train_model.py first.")
    if not profiles_path.exists():
        raise FileNotFoundError(
            f"2026 team profiles not found at {profiles_path}. Run src/data/prepare_real_ipl_data.py first."
        )
    if not h2h_path.exists():
        raise FileNotFoundError(f"H2H file not found at {h2h_path}. Run src/data/prepare_real_ipl_data.py first.")

    model_payload = joblib.load(model_path)
    profiles = pd.read_csv(profiles_path)
    h2h_df = pd.read_csv(h2h_path)
    h2h_lookup: Dict[Tuple[str, str], float] = {
        (row["team_a"], row["team_b"]): float(row["a_win_rate"])
        for _, row in h2h_df.iterrows()
    }
    pair_probs = precompute_pair_probs(model_payload, profiles, h2h_lookup)

    winners: Dict[str, int] = {team: 0 for team in profiles["team"].tolist()}
    for _ in range(simulations):
        champion = simulate_season(profiles, pair_probs)
        winners[champion] += 1

    result = pd.DataFrame(
        {
            "team": list(winners.keys()),
            "winner_probability": [winners[t] / simulations for t in winners],
        }
    ).sort_values("winner_probability", ascending=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    print(f"Saved 2026 winner probabilities to: {output_path}")
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict IPL 2026 title winner probabilities.")
    parser.add_argument("--simulations", type=int, default=5000, help="Number of Monte Carlo seasons")
    args = parser.parse_args()

    if args.simulations <= 0:
        raise ValueError("--simulations must be a positive integer")

    main(args.simulations)
