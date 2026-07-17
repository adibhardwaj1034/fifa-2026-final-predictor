"""
Data loading and feature engineering for the Spain vs Argentina
World Cup 2026 final prediction project.
"""
import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Pre-tournament FIFA ranking snapshot (11 June 2026 official update).
# Included as context only -- live in-tournament rankings shift after every
# match and different trackers disagree on exact points, so this is used
# as a coarse "which side entered the tournament higher-rated" signal.
FIFA_RANKING = {
    "Argentina": {"rank": 1, "points": 1887.0},
    "Spain": {"rank": 2, "points": 1877.0},
}


def load_h2h():
    """All-time Spain vs Argentina meetings, oriented to spain_goals / argentina_goals."""
    df = pd.read_csv(DATA_DIR / "head_to_head.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    def spain_goals(row):
        return row.home_goals if row.home_team == "Spain" else row.away_goals

    def argentina_goals(row):
        return row.home_goals if row.home_team == "Argentina" else row.away_goals

    df["spain_goals"] = df.apply(spain_goals, axis=1)
    df["argentina_goals"] = df.apply(argentina_goals, axis=1)
    df["margin"] = df["spain_goals"] - df["argentina_goals"]
    df["outcome"] = np.select(
        [df["margin"] > 0, df["margin"] == 0, df["margin"] < 0],
        ["Spain", "Draw", "Argentina"],
        default="Draw",
    )
    return df


def load_tournament_form(team):
    fname = "spain_wc2026.csv" if team == "Spain" else "argentina_wc2026.csv"
    df = pd.read_csv(DATA_DIR / fname, parse_dates=["date"])
    return df


def tournament_summary(team):
    """Aggregate attack/defense stats from a team's 2026 World Cup run so far."""
    df = load_tournament_form(team)
    matches = len(df)
    goals_for = df["team_goals"].sum()
    goals_against = df["opp_goals"].sum()
    wins = (df["result"] == "W").sum()
    draws = (df["result"] == "D").sum()
    losses = (df["result"] == "L").sum()
    clean_sheets = (df["opp_goals"] == 0).sum()
    went_to_extra_time = (df["extra_time"] == "Yes").sum()
    return {
        "team": team,
        "matches": matches,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "goals_for": int(goals_for),
        "goals_against": int(goals_against),
        "avg_goals_for": goals_for / matches,
        "avg_goals_against": goals_against / matches,
        "clean_sheets": int(clean_sheets),
        "extra_time_games": int(went_to_extra_time),
        "win_rate": wins / matches,
    }


def h2h_rolling_features():
    """
    Build a leakage-safe feature table: for every historical h2h match,
    compute features using ONLY the meetings that happened before it,
    plus the eventual outcome as the label. Also returns the feature
    vector for the *next* (unseen) meeting -- the World Cup 2026 final.
    """
    df = load_h2h()
    rows = []
    for i in range(len(df)):
        prior = df.iloc[:i]
        if len(prior) == 0:
            # First-ever meeting: no history yet, use neutral priors.
            spain_win_rate = 0.5
            draw_rate = 0.0
            avg_margin = 0.0
            n_prior = 0
        else:
            spain_win_rate = (prior["outcome"] == "Spain").mean()
            draw_rate = (prior["outcome"] == "Draw").mean()
            avg_margin = prior["margin"].mean()
            n_prior = len(prior)

        days_since_last = (
            (df.iloc[i]["date"] - prior.iloc[-1]["date"]).days if len(prior) else np.nan
        )
        is_world_cup = 1 if df.iloc[i]["competition"] == "FIFA World Cup" else 0

        rows.append(
            {
                "match_index": i,
                "date": df.iloc[i]["date"],
                "n_prior_meetings": n_prior,
                "prior_spain_win_rate": spain_win_rate,
                "prior_draw_rate": draw_rate,
                "prior_avg_margin": avg_margin,
                "days_since_last_meeting": days_since_last,
                "is_world_cup": is_world_cup,
                "outcome": df.iloc[i]["outcome"],
            }
        )

    feat_df = pd.DataFrame(rows)

    # Feature vector for the unseen 2026 final (uses ALL 14 known meetings as prior).
    full = df
    next_features = {
        "n_prior_meetings": len(full),
        "prior_spain_win_rate": (full["outcome"] == "Spain").mean(),
        "prior_draw_rate": (full["outcome"] == "Draw").mean(),
        "prior_avg_margin": full["margin"].mean(),
        "days_since_last_meeting": (pd.Timestamp("2026-07-19") - full["date"].max()).days,
        "is_world_cup": 1,  # the final IS a World Cup match
    }
    return feat_df, next_features


if __name__ == "__main__":
    print(load_h2h())
    print(tournament_summary("Spain"))
    print(tournament_summary("Argentina"))
