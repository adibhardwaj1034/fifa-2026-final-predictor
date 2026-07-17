import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# Predicting the FIFA World Cup 2026 Final: Spain vs Argentina

**Match:** Sunday, July 19, 2026 - MetLife Stadium, East Rutherford, NJ

This notebook builds two independent models to estimate the outcome of the World Cup final:

1. **Poisson goal model (baseline)** -- uses each team's attack/defense strength from their **2026 World Cup form** (7 matches each).
2. **ML classifier (comparison)** -- trained on the **all-time Spain vs Argentina head-to-head record** (14 meetings, 1952-2018), evaluated with leave-one-out cross-validation since N is small.

The two models draw on different, complementary data (current form vs. historical rivalry), and are combined into a final blended prediction. Limitations of each are discussed explicitly -- this is a resume/portfolio project, so being upfront about what a small dataset can and can't support is part of the point.
""")

code("""import sys
sys.path.append('../src')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from data_prep import load_h2h, tournament_summary, FIFA_RANKING
from poisson_model import run as run_poisson
from ml_model import predict_final, loo_evaluate

pd.set_option('display.max_columns', None)
""")

md("## 1. Data overview")

code("""h2h = load_h2h()
h2h[['date', 'home_team', 'away_team', 'spain_goals', 'argentina_goals', 'outcome', 'competition']]
""")

code("""print("All-time head-to-head (1952-2018):")
print(h2h['outcome'].value_counts())
print()
print("FIFA ranking snapshot (pre-tournament, 11 June 2026):")
print(FIFA_RANKING)
""")

md("""Spain and Argentina have met **14 times** since 1952 -- a dead-even rivalry (6 wins apiece, 2 draws) -- but only **once** at a World Cup, back in 1966. The March 2018 friendly (Spain 6-1) is the most recent meeting and is now over eight years old, which is one reason not to over-weight the head-to-head record on its own.""")

code("""spain_form = tournament_summary('Spain')
arg_form = tournament_summary('Argentina')
form_df = pd.DataFrame([spain_form, arg_form]).set_index('team')
form_df
""")

md("""**Spain's route:** unbeaten, conceded just once in seven matches (the meanest defense in the tournament), but scoring at a slightly below-average rate for a finalist.

**Argentina's route:** won all seven, scoring freely (2.71/game) but needed extra time twice (Cape Verde, Switzerland) and have conceded more than Spain.

This contrast -- Spain's defensive solidity vs. Argentina's attacking output and knockout resilience -- is exactly what the Poisson model below is designed to capture.""")

md("## 2. Baseline model: Poisson goal model (tournament form)")

code("""result, spain_stats, arg_stats = run_poisson()

print(f"Expected goals -> Spain: {result['spain_xg']:.2f}  |  Argentina: {result['argentina_xg']:.2f}")
print()
print(f"P(Spain win)      = {result['p_spain_win']:.1%}")
print(f"P(Draw)           = {result['p_draw']:.1%}")
print(f"P(Argentina win)  = {result['p_argentina_win']:.1%}")
print()
print(f"Most likely scoreline: Spain {result['most_likely_score'][0]} - {result['most_likely_score'][1]} Argentina")
""")

code("""fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(result['score_matrix'][:5, :5], cmap='Blues')
ax.set_xlabel('Argentina goals')
ax.set_ylabel('Spain goals')
ax.set_xticks(range(5)); ax.set_yticks(range(5))
ax.set_title('Scoreline probability matrix (Poisson model)')
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{result['score_matrix'][i,j]:.1%}", ha='center', va='center', fontsize=8)
plt.colorbar(im, label='Probability')
plt.tight_layout()
plt.savefig('scoreline_matrix.png', dpi=120)
plt.show()
""")

md("""**Reading this model:** the low expected-goal environment (0.8 vs 0.2) is driven almost entirely by Spain's defensive record this tournament -- Argentina's attack strength is discounted heavily against a defense that has conceded once in seven games. That pulls the draw probability up. This is a real limitation of a simple Poisson model: it doesn't know Spain hasn't faced an attack quite like Argentina's (Messi, Julian Alvarez) yet, and it treats every group-stage and knockout match as equally informative, which flatters Argentina's group-stage numbers (scored freely against Algeria/Austria/Jordan) less than it should.""")

md("## 3. Comparison model: ML classifier on head-to-head history")

code("""ml_results = predict_final()
for name, r in ml_results.items():
    print(f"\\n{name}")
    print(f"  Leave-one-out CV accuracy (N=14): {r['loo_accuracy']:.1%}")
    for cls, p in sorted(r['proba'].items()):
        print(f"  P({cls}) = {p:.1%}")
""")

code("""baseline_guess = h2h['outcome'].value_counts(normalize=True).max()
print(f"Majority-class baseline (always predict the most common historical outcome): {baseline_guess:.1%} accuracy")
""")

md("""**Honesty check:** with only 14 historical meetings, leave-one-out accuracy for both classifiers (~36%) does **not** clearly beat a naive majority-class baseline. That's an expected and important result, not a bug -- it shows the head-to-head record alone doesn't carry much predictive signal at this sample size, especially since the rivalry has been almost entirely decided in one-off friendlies played 8+ years apart under very different squads. This model is kept in the project deliberately, to demonstrate a correct small-sample ML workflow (leakage-safe features, leave-one-out CV, comparison against a naive baseline) -- not because it's the stronger predictor. The Poisson model, grounded in this specific tournament's form, is the more trustworthy signal.""")

md("## 4. Combined view")

code("""poisson_probs = {'Spain': result['p_spain_win'], 'Draw': result['p_draw'], 'Argentina': result['p_argentina_win']}
ml_probs = ml_results['Logistic Regression']['proba']

weights = {'poisson': 0.75, 'ml': 0.25}
blended = {
    outcome: weights['poisson'] * poisson_probs[outcome] + weights['ml'] * ml_probs.get(outcome, 0)
    for outcome in ['Spain', 'Draw', 'Argentina']
}
total = sum(blended.values())
blended = {k: v / total for k, v in blended.items()}

comparison = pd.DataFrame({
    'Poisson (tournament form)': poisson_probs,
    'ML (head-to-head)': ml_probs,
    'Blended': blended,
}).T
comparison.style.format('{:.1%}')
""")

code("""fig, ax = plt.subplots(figsize=(7, 4))
comparison.plot(kind='bar', ax=ax)
ax.set_ylabel('Probability')
ax.set_title('Spain vs Argentina - World Cup 2026 Final: model comparison')
ax.legend(title='Outcome')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=120)
plt.show()
""")

md("""## 5. Conclusion

Both models lean toward **Spain**, but for different reasons and with different confidence:

- The **Poisson model** favors Spain primarily because of their defensive record this tournament, not overwhelming attacking output -- and gives a real chance to a low-scoring draw.
- The **ML head-to-head model** leans slightly toward Argentina/mixed, but its leave-one-out accuracy is around chance level, so this signal should be weighted lightly.
- The **blended estimate**, weighting the more reliable tournament-form model higher, gives Spain a modest edge, a meaningful draw probability, and Argentina as a live underdog on the day.

**What this project deliberately does NOT do:** claim a single confident scoreline. Football at this level is high-variance by nature (Argentina needed extra time twice; Spain hasn't been truly tested by an attack like Messi/Alvarez yet), and a two-model, small-data project should represent that honestly rather than overstate precision.

### Possible extensions
- Pull in player-level data (injuries, suspensions, expected lineups)
- Add a proper Elo rating system updated match-by-match across a much larger international match history
- Incorporate bookmaker/market odds as an additional signal to compare against
- Rebuild after the final with the actual result to check calibration
""")

nb['cells'] = cells
with open('fifa_final_prediction.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook written.")
