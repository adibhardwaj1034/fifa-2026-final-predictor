# Spain vs Argentina: World Cup 2026 Final Predictor

A prediction project for the FIFA World Cup 2026 final (Spain vs Argentina, Sunday July 19, MetLife Stadium), built as a portfolio piece — not just to produce a number, but to demonstrate a full, honest small-data ML workflow: leakage-safe feature engineering, model comparison, and clear-eyed reporting of what each model can and can't support.

## Approach

Two independent models, built from two different (deliberately scoped) data sources:

| Model | Data used | What it captures |
|---|---|---|
| **Poisson goal model** (baseline) | Each team's 2026 World Cup match-by-match results (7 games each) | Current attacking/defensive form — the most relevant, up-to-date signal |
| **ML classifier** (comparison) | All-time Spain vs Argentina head-to-head record (14 meetings, 1952–2018) | Long-run rivalry trend, evaluated with leave-one-out CV since N is small |

The two are blended into a final probability, weighted toward the tournament-form model.

**Why this scope:** the project intentionally uses head-to-head history and current tournament form rather than a full multi-decade international results database — it's meant to be a focused, explainable final-specific analysis rather than a general-purpose match predictor.

## Key finding worth highlighting on a resume/in an interview

The ML classifier's leave-one-out accuracy on the 14 historical meetings (~36%) does **not** clearly beat a naive majority-class baseline. This is reported honestly rather than hidden — with N=14 and an 8-year gap since the sides last met, that's the expected, correct outcome, and recognizing it (rather than overselling the model) is itself the point of including it.

## Project structure

```
fifa-final-predictor/
├── data/
│   ├── head_to_head.csv          # All 14 Spain-Argentina meetings, 1952-2018
│   ├── spain_wc2026.csv          # Spain's 7 matches at WC 2026
│   └── argentina_wc2026.csv      # Argentina's 7 matches at WC 2026
├── src/
│   ├── data_prep.py              # Loading + leakage-safe feature engineering
│   ├── poisson_model.py          # Baseline: Poisson goal model
│   └── ml_model.py               # Comparison: Logistic Regression / Random Forest, LOO-CV
├── notebooks/
│   └── fifa_final_prediction.ipynb   # Full walkthrough, EDA, both models, comparison
├── app/
│   └── streamlit_app.py          # Interactive live-prediction app
├── requirements.txt
└── README.md
```

## Running it

```bash
pip install -r requirements.txt

# Notebook
jupyter notebook notebooks/fifa_final_prediction.ipynb

# App
streamlit run app/streamlit_app.py

# Or just the models from the command line
python src/poisson_model.py
python src/ml_model.py
```

## Data sources

- Head-to-head record: 11v11.com, cross-checked against Bolavip's all-time tally (6-6-2 across 14 meetings)
- World Cup 2026 match results: FIFA.com, ESPN, UEFA.com, Yahoo Sports (as of July 17, 2026, ahead of the final)
- FIFA ranking snapshot: FIFA/Coca-Cola World Ranking, 11 June 2026 official update (pre-tournament; included as light context only, since live in-tournament rankings shift after every match)

## Limitations (stated deliberately, not swept under the rug)

- 14 head-to-head matches is a small sample for any ML model — see the "key finding" above.
- The Poisson model treats every tournament match as equally informative, which likely flatters Argentina's high-scoring group games (vs. Algeria, Austria, Jordan) less than it should relative to their tougher knockout run.
- Neither model incorporates lineups, injuries/suspensions, or in-game factors (referee, weather, travel).
- This is a single-match prediction for a high-variance sport — treat the output as a probability estimate, not a scoreline guarantee.

## Possible extensions

- Elo ratings updated match-by-match across full international football history
- Player-level features (lineups, injuries, suspensions)
- Betting market odds as a comparison/calibration signal
- Post-match update comparing predicted vs. actual result
