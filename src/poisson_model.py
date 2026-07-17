"""
Baseline: a Poisson goal-scoring model built from each team's attack and
defense strength during the 2026 World Cup so far. This is the standard,
well-established approach (Dixon-Coles style, simplified) for football
score prediction -- no training data or ML needed, just each team's
scoring rate relative to the tournament-wide scoring rate.
"""
import numpy as np
from scipy.stats import poisson
from data_prep import tournament_summary


def tournament_average_goals(spain_stats, arg_stats):
    """Average goals per team per match across both teams' games this WC."""
    total_goals = spain_stats["goals_for"] + arg_stats["goals_for"]
    total_matches = spain_stats["matches"] + arg_stats["matches"]
    return total_goals / total_matches


def expected_goals(spain_stats, arg_stats, league_avg):
    """
    Expected goals for the final, combining each side's attack strength
    with the opponent's defensive strength, relative to the tournament
    scoring average.
    """
    spain_attack = spain_stats["avg_goals_for"] / league_avg
    spain_defense = spain_stats["avg_goals_against"] / league_avg
    arg_attack = arg_stats["avg_goals_for"] / league_avg
    arg_defense = arg_stats["avg_goals_against"] / league_avg

    spain_xg = spain_attack * arg_defense * league_avg
    arg_xg = arg_attack * spain_defense * league_avg
    return spain_xg, arg_xg


def match_outcome_probabilities(spain_xg, arg_xg, max_goals=8):
    """
    Full scoreline probability matrix via independent Poisson goals,
    collapsed into Spain win / Draw / Argentina win probabilities.
    """
    spain_probs = [poisson.pmf(i, spain_xg) for i in range(max_goals + 1)]
    arg_probs = [poisson.pmf(i, arg_xg) for i in range(max_goals + 1)]

    score_matrix = np.outer(spain_probs, arg_probs)  # rows=Spain goals, cols=Argentina goals

    p_spain_win = np.tril(score_matrix, -1).sum()
    p_draw = np.trace(score_matrix)
    p_arg_win = np.triu(score_matrix, 1).sum()

    most_likely_idx = np.unravel_index(np.argmax(score_matrix), score_matrix.shape)

    return {
        "spain_xg": spain_xg,
        "argentina_xg": arg_xg,
        "p_spain_win": p_spain_win,
        "p_draw": p_draw,
        "p_argentina_win": p_arg_win,
        "most_likely_score": most_likely_idx,  # (spain_goals, argentina_goals)
        "score_matrix": score_matrix,
    }


def run():
    spain_stats = tournament_summary("Spain")
    arg_stats = tournament_summary("Argentina")
    league_avg = tournament_average_goals(spain_stats, arg_stats)
    spain_xg, arg_xg = expected_goals(spain_stats, arg_stats, league_avg)
    result = match_outcome_probabilities(spain_xg, arg_xg)
    return result, spain_stats, arg_stats


if __name__ == "__main__":
    result, spain_stats, arg_stats = run()
    print(f"Spain xG: {result['spain_xg']:.2f} | Argentina xG: {result['argentina_xg']:.2f}")
    print(f"P(Spain win)     = {result['p_spain_win']:.1%}")
    print(f"P(Draw)          = {result['p_draw']:.1%}")
    print(f"P(Argentina win) = {result['p_argentina_win']:.1%}")
    print(f"Most likely scoreline: Spain {result['most_likely_score'][0]} - "
          f"{result['most_likely_score'][1]} Argentina")
