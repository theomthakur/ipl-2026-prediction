# IPL 2026 Title Predictor

An IPL 2026 prediction project that uses real Cricsheet match data, engineered player/team/venue features, multi-model tuning, and Monte Carlo simulation to estimate each team's title odds.

## Summary

The project downloads and processes real IPL history, builds leakage-safe pre-match features, tunes several machine learning models with season-aware validation, combines the strongest methods into a weighted ensemble, and simulates the 2026 season to produce title probabilities. A Streamlit dashboard lets you explore the latest outputs interactively.

## Tech Stack

- Python
- pandas
- scikit-learn
- joblib
- Streamlit
- Plotly
- Docker

## What this project does

1. Downloads IPL JSON data from Cricsheet.
2. Builds leakage-safe pre-match features from ball-by-ball and team metadata.
3. Tunes multiple models with season-wise walk-forward validation.
4. Builds a weighted ensemble for final match-win probabilities.
5. Simulates the IPL 2026 league + playoffs many times.
6. Outputs title-winning probabilities for each team.

## Project structure

- `src/data/prepare_real_ipl_data.py` - Build leakage-safe real historical match features and 2026 team profiles.
- `src/train_model.py` - Train and evaluate the match outcome model.
- `src/predict_ipl_2026.py` - Simulate IPL 2026 and estimate champion probabilities.
- `data/` - Generated datasets.
- `models/` - Saved trained model.
- `outputs/` - Prediction outputs.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run end-to-end

```bash
python src/data/prepare_real_ipl_data.py
python src/train_model.py
python src/predict_ipl_2026.py --simulations 5000
```

## Run UI

```bash
streamlit run src/ui/app.py
```

## One-click local run

```bash
bash run_one_click.sh
```

## One-click Docker run

```bash
docker compose up --build
```

Then open: http://localhost:8501

The UI lets you:

- Run fresh Monte Carlo simulations with a slider.
- See the top predicted winner and full probability distribution.
- Inspect model metrics from the latest training run.

## Outputs

- `data/ipl_matches_real_features_2008_2025.csv`
- `data/ipl_team_profiles_2026_real.csv`
- `data/ipl_h2h_real_2025.csv`
- `models/match_outcome_model.joblib`
- `outputs/model_metrics.json`
- `outputs/model_method_comparison.json`
- `outputs/ipl_2026_winner_probabilities.csv`

## Notes

- Training data is real IPL match data up to 2025 (to avoid 2026 leakage).
- Source: https://cricsheet.org/downloads/

## Advanced factors included

- Venue-specific team strength (team win history by venue).
- Venue city weather proxies (temperature, humidity, dew pressure, batting-friendliness).
- Playing XI continuity signal (overlap with recent XI selections).
- Player availability proxy (presence of historically core players in XI).
- Phase metrics (recent powerplay run rate and death-over run rate).
- Pitch-type matchup signal (spin/pace/balanced surface-specific team win rates).
- Auction/transfer stability proxy (offseason squad continuity across seasons).
- Player-level probable XI batting form signal.
- Player-level probable XI bowling impact signal.
- Player-level probable XI experience depth.
- Injury-risk proxy from expected-XI absences in recent matches.

## Modeling methods

- Random Forest
- Extra Trees
- HistGradientBoosting
- Gradient Boosting
- Logistic Regression
- Gaussian Naive Bayes
- Weighted ensemble of top methods
