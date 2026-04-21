from __future__ import annotations

import json
import zipfile
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Deque, DefaultDict, Dict, List, Set, Tuple

import pandas as pd

CRICSHEET_IPL_ZIP_URL = "https://cricsheet.org/downloads/ipl_json.zip"

VENUE_KEYWORDS = {
    "wankhede": {"city": "Mumbai", "pitch_type": "balanced", "dew_prone": 0.85, "base_temp": 30.0, "base_humidity": 0.72},
    "chepauk": {"city": "Chennai", "pitch_type": "spin", "dew_prone": 0.55, "base_temp": 33.0, "base_humidity": 0.66},
    "eden gardens": {"city": "Kolkata", "pitch_type": "balanced", "dew_prone": 0.70, "base_temp": 31.0, "base_humidity": 0.74},
    "m chinnaswamy": {"city": "Bengaluru", "pitch_type": "pace", "dew_prone": 0.45, "base_temp": 29.0, "base_humidity": 0.58},
    "rajiv gandhi international stadium": {"city": "Hyderabad", "pitch_type": "balanced", "dew_prone": 0.60, "base_temp": 31.0, "base_humidity": 0.61},
    "sawai mansingh": {"city": "Jaipur", "pitch_type": "spin", "dew_prone": 0.35, "base_temp": 34.0, "base_humidity": 0.42},
    "arun jaitley": {"city": "Delhi", "pitch_type": "balanced", "dew_prone": 0.50, "base_temp": 34.0, "base_humidity": 0.50},
    "punjab cricket association": {"city": "Mohali", "pitch_type": "pace", "dew_prone": 0.45, "base_temp": 30.0, "base_humidity": 0.54},
    "narendra modi": {"city": "Ahmedabad", "pitch_type": "balanced", "dew_prone": 0.40, "base_temp": 35.0, "base_humidity": 0.48},
    "ekana": {"city": "Lucknow", "pitch_type": "spin", "dew_prone": 0.35, "base_temp": 33.0, "base_humidity": 0.46},
    "dr ys rajasekhara": {"city": "Visakhapatnam", "pitch_type": "balanced", "dew_prone": 0.72, "base_temp": 31.0, "base_humidity": 0.76},
    "brabourne": {"city": "Mumbai", "pitch_type": "balanced", "dew_prone": 0.82, "base_temp": 30.0, "base_humidity": 0.72},
    "dy patil": {"city": "Navi Mumbai", "pitch_type": "balanced", "dew_prone": 0.78, "base_temp": 30.0, "base_humidity": 0.71},
}

DEFAULT_VENUE_META = {
    "city": "Unknown",
    "pitch_type": "balanced",
    "dew_prone": 0.5,
    "base_temp": 31.0,
    "base_humidity": 0.58,
}

CURRENT_TEAMS_2026 = [
    "Chennai Super Kings",
    "Mumbai Indians",
    "Royal Challengers Bengaluru",
    "Kolkata Knight Riders",
    "Sunrisers Hyderabad",
    "Rajasthan Royals",
    "Delhi Capitals",
    "Punjab Kings",
    "Gujarat Titans",
    "Lucknow Super Giants",
]

TEAM_NAME_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
}


@dataclass
class TeamState:
    matches: int = 0
    wins: int = 0
    elo: float = 1500.0
    recent_results: Deque[int] = field(default_factory=lambda: deque(maxlen=10))
    recent_pp_rr: Deque[float] = field(default_factory=lambda: deque(maxlen=10))
    recent_death_rr: Deque[float] = field(default_factory=lambda: deque(maxlen=10))
    recent_xi_continuity: Deque[float] = field(default_factory=lambda: deque(maxlen=10))
    recent_availability: Deque[float] = field(default_factory=lambda: deque(maxlen=10))
    recent_injury_risk: Deque[float] = field(default_factory=lambda: deque(maxlen=10))
    last_xi: Set[str] = field(default_factory=set)
    player_counts: Counter = field(default_factory=Counter)
    player_match_counts: Counter = field(default_factory=Counter)
    player_bat_sr_sum: DefaultDict[str, float] = field(default_factory=lambda: defaultdict(float))
    player_bowl_impact_sum: DefaultDict[str, float] = field(default_factory=lambda: defaultdict(float))
    player_total_impact_sum: DefaultDict[str, float] = field(default_factory=lambda: defaultdict(float))


def normalize_team(team: str) -> str:
    return TEAM_NAME_MAP.get(team, team)


def parse_season_to_int(season_raw: str) -> int:
    if "/" in season_raw:
        return int(season_raw.split("/")[0])
    return int(season_raw)


def infer_venue_meta(venue_name: str) -> Dict[str, float | str]:
    venue_lower = venue_name.lower()
    for keyword, meta in VENUE_KEYWORDS.items():
        if keyword in venue_lower:
            return dict(meta)
    return dict(DEFAULT_VENUE_META)


def estimate_weather_indices(date_obj: datetime, venue_name: str) -> Dict[str, float]:
    meta = infer_venue_meta(venue_name)
    month = date_obj.month

    # IPL generally runs Mar-May; this gives a lightweight, deterministic weather proxy.
    month_heat_bump = {3: 0.0, 4: 1.0, 5: 1.8}.get(month, 0.5)
    month_humidity_shift = {3: -0.03, 4: 0.0, 5: 0.04}.get(month, 0.0)

    temp_c = float(meta["base_temp"]) + month_heat_bump
    humidity = max(0.20, min(0.95, float(meta["base_humidity"]) + month_humidity_shift))
    dew_index = max(0.0, min(1.0, (humidity * float(meta["dew_prone"])) ))

    # Batting-friendliness proxy from weather and surface.
    pitch_type = str(meta["pitch_type"])
    pitch_bonus = {"pace": 0.04, "balanced": 0.0, "spin": -0.03}.get(pitch_type, 0.0)
    batting_friendly = max(0.0, min(1.0, 0.45 + pitch_bonus + (temp_c - 30.0) * 0.01 - (humidity - 0.6) * 0.08))

    return {
        "temp_c": temp_c,
        "humidity": humidity,
        "dew_index": dew_index,
        "batting_friendly": batting_friendly,
    }


def smoothed_rate(value: float, count: int, prior: float, strength: float) -> float:
    return (value + prior * strength) / (count + strength)


def smoothed_mean(values: Deque[float], prior: float, strength: float) -> float:
    total = float(sum(values))
    count = len(values)
    return smoothed_rate(total, count, prior=prior, strength=strength)


def jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 0.5
    union = len(a | b)
    if union == 0:
        return 0.5
    return len(a & b) / union


def extract_phase_rr(match_obj: Dict) -> Dict[str, Dict[str, float]]:
    innings = match_obj.get("innings", [])
    team_phase: Dict[str, Dict[str, float]] = {}

    for inn in innings:
        # Cricsheet modern JSON format.
        team = inn.get("team") if isinstance(inn, dict) else None
        overs = inn.get("overs", []) if isinstance(inn, dict) else []
        if not team:
            continue

        pp_runs = 0.0
        pp_balls = 0
        death_runs = 0.0
        death_balls = 0

        for over in overs:
            over_num = over.get("over")
            deliveries = over.get("deliveries", [])
            if over_num is None:
                continue

            over_runs = 0.0
            balls = 0
            for d in deliveries:
                runs = d.get("runs", {})
                over_runs += float(runs.get("total", 0))
                balls += 1

            if over_num < 6:
                pp_runs += over_runs
                pp_balls += balls
            if over_num >= 16:
                death_runs += over_runs
                death_balls += balls

        pp_rr = (pp_runs * 6.0 / pp_balls) if pp_balls > 0 else 8.0
        death_rr = (death_runs * 6.0 / death_balls) if death_balls > 0 else 10.0

        team_phase[normalize_team(team)] = {
            "pp_rr": pp_rr,
            "death_rr": death_rr,
        }

    return team_phase


def extract_player_match_stats(match_obj: Dict, team_a: str, team_b: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    innings = match_obj.get("innings", [])
    stats: Dict[str, Dict[str, Dict[str, float]]] = {
        team_a: defaultdict(lambda: {
            "bat_runs": 0.0,
            "bat_balls": 0.0,
            "bowl_runs": 0.0,
            "bowl_balls": 0.0,
            "wickets": 0.0,
        }),
        team_b: defaultdict(lambda: {
            "bat_runs": 0.0,
            "bat_balls": 0.0,
            "bowl_runs": 0.0,
            "bowl_balls": 0.0,
            "wickets": 0.0,
        }),
    }

    non_bowler_wickets = {
        "run out",
        "retired hurt",
        "retired out",
        "obstructing the field",
        "handled the ball",
    }

    for inn in innings:
        batting_team_raw = inn.get("team") if isinstance(inn, dict) else None
        overs = inn.get("overs", []) if isinstance(inn, dict) else []
        if not batting_team_raw:
            continue

        batting_team = normalize_team(batting_team_raw)
        if batting_team not in {team_a, team_b}:
            continue
        bowling_team = team_b if batting_team == team_a else team_a

        for over in overs:
            deliveries = over.get("deliveries", [])
            for d in deliveries:
                batter = d.get("batter") or d.get("batsman")
                bowler = d.get("bowler")
                runs = d.get("runs", {})
                extras = d.get("extras", {})

                batter_runs = float(runs.get("batter", runs.get("batsman", 0.0)))
                total_runs = float(runs.get("total", 0.0))

                is_legal_ball = "wides" not in extras and "noballs" not in extras and "no_ball" not in extras

                if batter:
                    stats[batting_team][batter]["bat_runs"] += batter_runs
                    if is_legal_ball:
                        stats[batting_team][batter]["bat_balls"] += 1.0

                if bowler:
                    stats[bowling_team][bowler]["bowl_runs"] += total_runs
                    if is_legal_ball:
                        stats[bowling_team][bowler]["bowl_balls"] += 1.0

                wickets = d.get("wickets", [])
                if bowler and wickets:
                    for w in wickets:
                        kind = str(w.get("kind", "")).lower()
                        if kind not in non_bowler_wickets:
                            stats[bowling_team][bowler]["wickets"] += 1.0

    return stats


def expected_xi_players(team_state: TeamState, size: int = 11) -> Set[str]:
    if len(team_state.player_match_counts) == 0:
        return set()

    ranked = sorted(
        team_state.player_match_counts.items(),
        key=lambda kv: team_state.player_total_impact_sum[kv[0]] / max(1.0, float(kv[1])),
        reverse=True,
    )
    return {player for player, _ in ranked[:size]}


def expected_xi_form(team_state: TeamState, xi_players: Set[str]) -> Dict[str, float]:
    if len(xi_players) == 0:
        return {
            "bat_form": 110.0,
            "bowl_form": 0.0,
            "experience": 1.0,
        }

    bat_vals: List[float] = []
    bowl_vals: List[float] = []
    exp_vals: List[float] = []

    for player in xi_players:
        apps = max(1.0, float(team_state.player_match_counts.get(player, 0.0)))
        bat_vals.append(team_state.player_bat_sr_sum[player] / apps)
        bowl_vals.append(team_state.player_bowl_impact_sum[player] / apps)
        exp_vals.append(apps)

    return {
        "bat_form": float(sum(bat_vals) / len(bat_vals)),
        "bowl_form": float(sum(bowl_vals) / len(bowl_vals)),
        "experience": float(sum(exp_vals) / len(exp_vals)),
    }


def injury_absence_proxy(expected_xi: Set[str], current_xi: Set[str]) -> float:
    if len(expected_xi) == 0:
        return 0.35
    overlap = len(expected_xi & current_xi)
    return 1.0 - (overlap / max(1.0, float(len(expected_xi))))


def download_if_missing(zip_path: Path) -> None:
    if zip_path.exists():
        return

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request

    with urllib.request.urlopen(CRICSHEET_IPL_ZIP_URL) as resp:
        zip_path.write_bytes(resp.read())


def load_ipl_matches(zip_path: Path, max_train_season: int) -> List[Dict]:
    matches: List[Dict] = []
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            if not name.endswith(".json"):
                continue

            obj = json.loads(zf.read(name))
            info = obj.get("info", {})
            event = info.get("event", {})

            event_name = event.get("name") if isinstance(event, dict) else None
            if event_name != "Indian Premier League":
                continue

            outcome = info.get("outcome", {})
            winner = outcome.get("winner")
            if not winner:
                # Skip no-result/tied matches without an explicit winner.
                continue

            teams = info.get("teams", [])
            if len(teams) != 2:
                continue

            team_a_raw = teams[0]
            team_b_raw = teams[1]

            date_raw = (info.get("dates") or [None])[0]
            if not date_raw:
                continue

            season = parse_season_to_int(str(info.get("season")))
            if season > max_train_season:
                continue

            toss = info.get("toss", {})
            toss_winner = toss.get("winner")
            toss_decision = toss.get("decision")

            players = info.get("players", {})
            team_a_xi = set(players.get(team_a_raw, []))
            team_b_xi = set(players.get(team_b_raw, []))
            phase_rr = extract_phase_rr(obj)
            player_stats = extract_player_match_stats(
                obj,
                normalize_team(team_a_raw),
                normalize_team(team_b_raw),
            )

            matches.append(
                {
                    "match_id": name.replace(".json", ""),
                    "date": datetime.strptime(date_raw, "%Y-%m-%d"),
                    "season": season,
                    "venue": str(info.get("venue", "Unknown Venue")),
                    "team_a": normalize_team(team_a_raw),
                    "team_b": normalize_team(team_b_raw),
                    "winner": normalize_team(winner),
                    "toss_winner": normalize_team(toss_winner) if toss_winner else None,
                    "toss_decision": toss_decision if toss_decision in {"bat", "field"} else "field",
                    "team_a_xi": team_a_xi,
                    "team_b_xi": team_b_xi,
                    "phase_rr": phase_rr,
                    "player_stats": player_stats,
                }
            )

    matches.sort(key=lambda x: (x["date"], x["match_id"]))
    return matches


def win_rate(wins: int, matches: int, prior: float = 0.5, strength: float = 8.0) -> float:
    return (wins + prior * strength) / (matches + strength)


def recent_rate(results: Deque[int], prior: float = 0.5, strength: float = 4.0) -> float:
    wins = sum(results)
    games = len(results)
    return (wins + prior * strength) / (games + strength)


def build_season_squads(matches: List[Dict]) -> Dict[int, Dict[str, Set[str]]]:
    season_squads: Dict[int, Dict[str, Set[str]]] = defaultdict(lambda: defaultdict(set))
    for m in matches:
        season = m["season"]
        season_squads[season][m["team_a"]].update(m.get("team_a_xi", set()))
        season_squads[season][m["team_b"]].update(m.get("team_b_xi", set()))
    return season_squads


def offseason_stability(team: str, season: int, season_squads: Dict[int, Dict[str, Set[str]]]) -> float:
    prev = season_squads.get(season - 1, {}).get(team, set())
    prev_prev = season_squads.get(season - 2, {}).get(team, set())
    return jaccard(prev, prev_prev)


def availability_proxy(team_state: TeamState, current_xi: Set[str]) -> float:
    if len(team_state.player_counts) == 0:
        return 0.5

    top_players = [p for p, _ in team_state.player_counts.most_common(7)]
    if len(top_players) == 0:
        return 0.5
    present = sum(1 for p in top_players if p in current_xi)
    return present / len(top_players)


def xi_continuity(team_state: TeamState, current_xi: Set[str]) -> float:
    if not team_state.last_xi:
        return 0.5
    if len(current_xi) == 0:
        return 0.5
    return len(team_state.last_xi & current_xi) / max(11, len(current_xi))


def pitch_win_rate(
    pitch_stats: Dict[Tuple[str, str], Dict[str, int]],
    team: str,
    pitch_type: str,
) -> float:
    rec = pitch_stats[(team, pitch_type)]
    return win_rate(rec["wins"], rec["games"], prior=0.5, strength=6.0)


def team_chase_win_rate(chase_stats: Dict[str, Dict[str, int]], team: str) -> float:
    rec = chase_stats[team]
    return win_rate(rec["wins"], rec["games"], prior=0.5, strength=8.0)


def build_real_feature_dataset(matches: List[Dict]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    states: Dict[str, TeamState] = defaultdict(TeamState)
    h2h: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(lambda: {"a_wins": 0, "games": 0})
    venue_stats: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(lambda: {"wins": 0, "games": 0})
    pitch_stats: Dict[Tuple[str, str], Dict[str, int]] = defaultdict(lambda: {"wins": 0, "games": 0})
    chase_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"wins": 0, "games": 0})
    season_squads = build_season_squads(matches)

    rows: List[Dict] = []

    for idx, m in enumerate(matches):
        team_a = m["team_a"]
        team_b = m["team_b"]
        winner = m["winner"]
        venue = m["venue"]
        season = m["season"]
        team_a_xi = m.get("team_a_xi", set())
        team_b_xi = m.get("team_b_xi", set())
        phase_rr = m.get("phase_rr", {})
        player_stats = m.get("player_stats", {})
        venue_meta = infer_venue_meta(venue)
        weather = estimate_weather_indices(m["date"], venue)
        pitch_type = str(venue_meta["pitch_type"])

        a_state = states[team_a]
        b_state = states[team_b]

        a_all = win_rate(a_state.wins, a_state.matches)
        b_all = win_rate(b_state.wins, b_state.matches)
        a_recent = recent_rate(a_state.recent_results)
        b_recent = recent_rate(b_state.recent_results)

        key = tuple(sorted((team_a, team_b)))
        record = h2h[key]
        if record["games"] == 0:
            h2h_a = 0.5
        else:
            first_team = key[0]
            first_win_rate = record["a_wins"] / record["games"]
            h2h_a = first_win_rate if team_a == first_team else (1.0 - first_win_rate)

        toss_won_by_a = 1 if m.get("toss_winner") == team_a else 0
        toss_decision_field = 1 if m.get("toss_decision") == "field" else 0
        team_a_win = 1 if winner == team_a else 0

        toss_winner = m.get("toss_winner")
        a_expected_to_chase = 0
        if toss_winner in {team_a, team_b}:
            if m.get("toss_decision") == "field":
                a_expected_to_chase = 1 if toss_winner == team_a else 0
            else:
                a_expected_to_chase = 0 if toss_winner == team_a else 1

        a_venue_record = venue_stats[(team_a, venue)]
        b_venue_record = venue_stats[(team_b, venue)]
        a_venue_rate = win_rate(a_venue_record["wins"], a_venue_record["games"], prior=0.5, strength=6.0)
        b_venue_rate = win_rate(b_venue_record["wins"], b_venue_record["games"], prior=0.5, strength=6.0)

        a_xi_cont = xi_continuity(a_state, team_a_xi)
        b_xi_cont = xi_continuity(b_state, team_b_xi)
        a_avail = availability_proxy(a_state, team_a_xi)
        b_avail = availability_proxy(b_state, team_b_xi)

        expected_a_xi = expected_xi_players(a_state)
        expected_b_xi = expected_xi_players(b_state)
        expected_a_form = expected_xi_form(a_state, expected_a_xi)
        expected_b_form = expected_xi_form(b_state, expected_b_xi)
        a_injury_absence = injury_absence_proxy(expected_a_xi, team_a_xi)
        b_injury_absence = injury_absence_proxy(expected_b_xi, team_b_xi)

        a_pp_rr = smoothed_mean(a_state.recent_pp_rr, prior=8.0, strength=4.0)
        b_pp_rr = smoothed_mean(b_state.recent_pp_rr, prior=8.0, strength=4.0)
        a_death_rr = smoothed_mean(a_state.recent_death_rr, prior=10.0, strength=4.0)
        b_death_rr = smoothed_mean(b_state.recent_death_rr, prior=10.0, strength=4.0)

        a_offseason = offseason_stability(team_a, season, season_squads)
        b_offseason = offseason_stability(team_b, season, season_squads)

        a_pitch_rate = pitch_win_rate(pitch_stats, team_a, pitch_type)
        b_pitch_rate = pitch_win_rate(pitch_stats, team_b, pitch_type)
        a_chase_rate = team_chase_win_rate(chase_stats, team_a)
        b_chase_rate = team_chase_win_rate(chase_stats, team_b)
        chase_skill_diff = a_chase_rate - b_chase_rate

        row = {
            "match_id": m["match_id"],
            "date": m["date"].strftime("%Y-%m-%d"),
            "season": season,
            "team_a": team_a,
            "team_b": team_b,
            "team_a_win": team_a_win,
            "feat_diff_win_rate_all": a_all - b_all,
            "feat_diff_win_rate_recent": a_recent - b_recent,
            "feat_diff_elo": (a_state.elo - b_state.elo) / 400.0,
            "feat_h2h_a_win_rate": h2h_a,
            "feat_toss_won_by_a": toss_won_by_a,
            "feat_toss_decision_field": toss_decision_field,
            "feat_diff_venue_win_rate": a_venue_rate - b_venue_rate,
            "feat_diff_xi_continuity_recent": smoothed_mean(a_state.recent_xi_continuity, prior=0.5, strength=4.0)
            - smoothed_mean(b_state.recent_xi_continuity, prior=0.5, strength=4.0),
            "feat_diff_availability_recent": smoothed_mean(a_state.recent_availability, prior=0.5, strength=4.0)
            - smoothed_mean(b_state.recent_availability, prior=0.5, strength=4.0),
            "feat_diff_expected_xi_bat_form": expected_a_form["bat_form"] - expected_b_form["bat_form"],
            "feat_diff_expected_xi_bowl_form": expected_a_form["bowl_form"] - expected_b_form["bowl_form"],
            "feat_diff_expected_xi_experience": expected_a_form["experience"] - expected_b_form["experience"],
            "feat_diff_injury_risk_proxy": smoothed_mean(a_state.recent_injury_risk, prior=0.35, strength=4.0)
            - smoothed_mean(b_state.recent_injury_risk, prior=0.35, strength=4.0),
            "feat_diff_pp_rr_recent": a_pp_rr - b_pp_rr,
            "feat_diff_death_rr_recent": a_death_rr - b_death_rr,
            "feat_diff_offseason_stability": a_offseason - b_offseason,
            "feat_diff_pitch_type_win_rate": a_pitch_rate - b_pitch_rate,
            "feat_diff_chase_win_rate": chase_skill_diff,
            "feat_weather_dew_index": weather["dew_index"],
            "feat_weather_batting_friendly": weather["batting_friendly"],
            "feat_a_expected_to_chase": a_expected_to_chase,
            "feat_weather_chase_interaction": (1.0 if a_expected_to_chase == 1 else -1.0)
            * weather["dew_index"]
            * chase_skill_diff,
            "feat_match_index_norm": (idx + 1) / max(1, len(matches)),
        }
        rows.append(row)

        # Update head-to-head after feature extraction to avoid leakage.
        if key[0] == winner:
            record["a_wins"] += 1
        record["games"] += 1

        # Elo update.
        expected_a = 1.0 / (1.0 + 10 ** ((b_state.elo - a_state.elo) / 400.0))
        score_a = float(team_a_win)
        k = 20.0
        a_state.elo += k * (score_a - expected_a)
        b_state.elo += k * ((1.0 - score_a) - (1.0 - expected_a))

        # Rolling aggregates update.
        a_state.matches += 1
        b_state.matches += 1
        a_state.wins += team_a_win
        b_state.wins += (1 - team_a_win)
        a_state.recent_results.append(team_a_win)
        b_state.recent_results.append(1 - team_a_win)

        venue_stats[(team_a, venue)]["games"] += 1
        venue_stats[(team_b, venue)]["games"] += 1
        if team_a_win == 1:
            venue_stats[(team_a, venue)]["wins"] += 1
        else:
            venue_stats[(team_b, venue)]["wins"] += 1

        pitch_stats[(team_a, pitch_type)]["games"] += 1
        pitch_stats[(team_b, pitch_type)]["games"] += 1
        if team_a_win == 1:
            pitch_stats[(team_a, pitch_type)]["wins"] += 1
        else:
            pitch_stats[(team_b, pitch_type)]["wins"] += 1

        chasing_team = None
        if toss_winner in {team_a, team_b}:
            if m.get("toss_decision") == "field":
                chasing_team = toss_winner
            else:
                chasing_team = team_b if toss_winner == team_a else team_a
        if chasing_team in {team_a, team_b}:
            chase_stats[chasing_team]["games"] += 1
            if winner == chasing_team:
                chase_stats[chasing_team]["wins"] += 1

        a_state.recent_xi_continuity.append(a_xi_cont)
        b_state.recent_xi_continuity.append(b_xi_cont)
        a_state.recent_availability.append(a_avail)
        b_state.recent_availability.append(b_avail)
        a_state.recent_injury_risk.append(a_injury_absence)
        b_state.recent_injury_risk.append(b_injury_absence)
        a_state.last_xi = set(team_a_xi)
        b_state.last_xi = set(team_b_xi)
        for player in team_a_xi:
            a_state.player_counts[player] += 1
        for player in team_b_xi:
            b_state.player_counts[player] += 1

        a_player_stats = player_stats.get(team_a, {})
        b_player_stats = player_stats.get(team_b, {})
        for player, p in a_player_stats.items():
            apps = 1.0
            bat_sr = (float(p.get("bat_runs", 0.0)) * 100.0) / max(1.0, float(p.get("bat_balls", 0.0)))
            bowl_impact = float(p.get("wickets", 0.0)) * 18.0 - (
                float(p.get("bowl_runs", 0.0)) * 6.0 / max(1.0, float(p.get("bowl_balls", 0.0)))
            )
            total_impact = 0.06 * bat_sr + bowl_impact

            a_state.player_match_counts[player] += apps
            a_state.player_bat_sr_sum[player] += bat_sr
            a_state.player_bowl_impact_sum[player] += bowl_impact
            a_state.player_total_impact_sum[player] += total_impact

        for player, p in b_player_stats.items():
            apps = 1.0
            bat_sr = (float(p.get("bat_runs", 0.0)) * 100.0) / max(1.0, float(p.get("bat_balls", 0.0)))
            bowl_impact = float(p.get("wickets", 0.0)) * 18.0 - (
                float(p.get("bowl_runs", 0.0)) * 6.0 / max(1.0, float(p.get("bowl_balls", 0.0)))
            )
            total_impact = 0.06 * bat_sr + bowl_impact

            b_state.player_match_counts[player] += apps
            b_state.player_bat_sr_sum[player] += bat_sr
            b_state.player_bowl_impact_sum[player] += bowl_impact
            b_state.player_total_impact_sum[player] += total_impact

        a_phase = phase_rr.get(team_a, {})
        b_phase = phase_rr.get(team_b, {})
        a_state.recent_pp_rr.append(float(a_phase.get("pp_rr", 8.0)))
        b_state.recent_pp_rr.append(float(b_phase.get("pp_rr", 8.0)))
        a_state.recent_death_rr.append(float(a_phase.get("death_rr", 10.0)))
        b_state.recent_death_rr.append(float(b_phase.get("death_rr", 10.0)))

    feature_df = pd.DataFrame(rows)

    profiles = []
    for team in CURRENT_TEAMS_2026:
        s = states[team]
        venue_rates = []
        for (team_key, _venue), v in venue_stats.items():
            if team_key == team and v["games"] > 0:
                venue_rates.append(v["wins"] / v["games"])

        expected_xi = expected_xi_players(s)
        expected_form = expected_xi_form(s, expected_xi)

        profiles.append(
            {
                "team": team,
                "win_rate_all": win_rate(s.wins, s.matches),
                "win_rate_recent": recent_rate(s.recent_results),
                "elo": s.elo,
                "venue_win_rate": smoothed_rate(sum(venue_rates), len(venue_rates), prior=0.5, strength=5.0),
                "xi_continuity_recent": smoothed_mean(s.recent_xi_continuity, prior=0.5, strength=4.0),
                "availability_recent": smoothed_mean(s.recent_availability, prior=0.5, strength=4.0),
                "pp_rr_recent": smoothed_mean(s.recent_pp_rr, prior=8.0, strength=4.0),
                "death_rr_recent": smoothed_mean(s.recent_death_rr, prior=10.0, strength=4.0),
                "offseason_stability": offseason_stability(team, 2026, season_squads),
                "pitch_win_rate_spin": pitch_win_rate(pitch_stats, team, "spin"),
                "pitch_win_rate_pace": pitch_win_rate(pitch_stats, team, "pace"),
                "pitch_win_rate_balanced": pitch_win_rate(pitch_stats, team, "balanced"),
                "chase_win_rate": team_chase_win_rate(chase_stats, team),
                "expected_xi_bat_form": expected_form["bat_form"],
                "expected_xi_bowl_form": expected_form["bowl_form"],
                "expected_xi_experience": expected_form["experience"],
                "injury_risk_proxy_recent": smoothed_mean(s.recent_injury_risk, prior=0.35, strength=4.0),
                "matches_seen": s.matches,
            }
        )
    profile_df = pd.DataFrame(profiles)

    h2h_rows: List[Dict] = []
    for (team_x, team_y), r in h2h.items():
        if r["games"] == 0:
            continue
        p_x = r["a_wins"] / r["games"]
        h2h_rows.append({"team_a": team_x, "team_b": team_y, "a_win_rate": p_x, "games": r["games"]})
        h2h_rows.append({"team_a": team_y, "team_b": team_x, "a_win_rate": 1.0 - p_x, "games": r["games"]})

    h2h_df = pd.DataFrame(h2h_rows)
    return feature_df, profile_df, h2h_df


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    data_dir = project_root / "data"

    zip_path = data_dir / "ipl_json.zip"
    download_if_missing(zip_path)

    matches = load_ipl_matches(zip_path, max_train_season=2025)
    feature_df, profile_df, h2h_df = build_real_feature_dataset(matches)

    feature_path = data_dir / "ipl_matches_real_features_2008_2025.csv"
    profile_path = data_dir / "ipl_team_profiles_2026_real.csv"
    h2h_path = data_dir / "ipl_h2h_real_2025.csv"

    feature_df.to_csv(feature_path, index=False)
    profile_df.to_csv(profile_path, index=False)
    h2h_df.to_csv(h2h_path, index=False)

    print(f"Saved real match features: {feature_path}")
    print(f"Saved 2026 team profiles: {profile_path}")
    print(f"Saved H2H lookup: {h2h_path}")
    print(f"Training matches used: {len(feature_df)}")


if __name__ == "__main__":
    main()