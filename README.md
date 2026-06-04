# PersonaForge Analytics

PersonaForge is a Streamlit dashboard for exploring game review personas, aspect sentiment, risk areas, and action priorities.

## What It Shows

- Persona segment distribution and risk map
- Persona-level aspect sentiment and score profiles
- Game-level persona and rating analysis
- Selectable action plan by persona, aspect, and game
- Impact score view
- Optional CSV/XLSX upload for new PersonaForge output files

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy On Streamlit Cloud

1. Push this folder to a GitHub repository.
2. Go to Streamlit Community Cloud.
3. Create a new app from the GitHub repo.
4. Set the main file path to:

```text
app.py
```

5. Deploy.

## Required Data Files

The app expects these files in `data/`:

- `new_persona_labeled_reviews.csv`
- `impact_score_global.csv`
- `sample_labeled_son.csv`

The current included data contains 96,000 reviews across 15 games.

## Upload Format

Uploaded CSV/XLSX files should include:

- `review_id`
- `game_name`
- `category`
- `rating`
- `persona_name`
- aspect sentiment columns such as `gameplay_sentiment`
- aspect score columns such as `gameplay_score`
