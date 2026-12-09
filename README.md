# BootlegPictures — Film Acquisition Prediction

## Business problem
BootlegPictures is a streaming platform that buys distribution rights to finished films, for example at festivals such as Sundance, before general release. Each year its acquisition team reviews hundreds of films. For each film it must decide **whether to buy**, **how much to bid**, **whether to give the film a cinema run first**, and **whether to buy worldwide or only domestic rights**. Today these calls rely on gut feeling. We build models that predict one film's commercial outcome from what is known when the deal is made.

**Stakeholder:** BootlegPictures' acquisition team.

**Main question:** For a film offered to us, what commercial outcome should we expect, and how should that change our bid and release plan?

## Sub-questions and targets
Each team member owns one target. Film counts are Metacritic films matched to sales data, 2000–2019 (from `master_clean.csv`).

| # | Sub-question | Target (y) | Model type | Films | Decision it drives |
|---|---|---|---|---|---|
| 1 | How much will the film earn? | log(worldwide box office) | Regression | ~5,100 | Bid ceiling, e.g. at most X% of predicted revenue |
| 2 | Will it lose money? | `flop` = worldwide box office < production budget | Classification | ~3,200 | If P(flop) is above a threshold, skip cinemas and release straight to streaming |
| 3 | Will most of its money come from abroad? | International share of box office > 50% | Classification | ~4,700 | Buy worldwide rights or domestic rights only |
| 4 | Will audiences like it? | Metacritic user score (alternative: opening weekend, ~6,600) | Regression | ~6,800 | How strongly to promote the film on the platform after the cinema window |

All models use the agreed time split: **train 2000–2013, validation 2014–2016, test 2017–2019**. 2020–2021 are excluded because of COVID. The `split` column in `master_clean.csv` already holds this.

## Why this needs machine learning
The decision is made per film, so it needs a per-film prediction, not a group average. Each film plays the role of a customer in the debt-collection example.

- **Statistics alone:** "Family films earn $X on average in winter." This describes past groups and says nothing specific about a new film.
- **Our models:** a prediction for this specific film, combining its budget, director, cast, studio, genre, runtime, rating, release month, metascore and plot. That means 20+ features plus text, which no table of averages can combine.

The plot summary needs a transformer to turn it into numbers, which is itself a reason the problem cannot be solved with descriptive statistics.

## Inputs and leakage rules
A model may only use information available when the acquisition deal is made. Anything known only after release would leak the answer (the model would see information it cannot have in practice).

| Allowed inputs (x) | Not allowed as inputs |
|---|---|
| Production budget (+ `budget_missing` flag) | User score (except as the target of model 4) |
| Genre, creative type, keywords (post-deal keywords removed) | Opening weekend |
| Studio, director, cast | Theatre count, average run per theatre |
| Runtime, age rating, release month | Domestic, international or worldwide box office |
| Plot summary (transformer embeddings) | Awards, Oscar keywords, "Early / Simultaneous VOD release" keyword |
| Metascore, assuming critics review the film at the festival before the deal | |

In `master_clean.csv` the columns needed to build targets but never allowed as inputs are listed in `LEAKAGE_COLS`: worldwide, domestic and international box office, opening weekend, user score.

## Data and cleaning
| Step | Owner | File | What |
|---|---|---|---|
| Sales money columns + targets | Luca | `LA_sales_money_cleaning.ipynb` | Impossible values, outliers, time split, first target definitions |
| Sales film info | Audrey | `AI_methods_Cleaned_Audrey.ipynb` | Release date → season, genre, runtime (60–240 rule), creative type, keywords |
| Metacritic categories | Idrees | `metacritic_eda_cleaning_idrees.ipynb` | Rating, studio (major/independent), genre, director, cast |
| Join + text | JP | `JP_Movie_Data_Cleaning_and_Matching.ipynb` | Title matching on title + year (±1), summary cleaning, `has_summary` |
| **Master table** | Idrees | `02_master_cleaning_idrees.ipynb` → `master_clean.csv` | Merges the above, removes duplicate films, keeps 2000–2019, one column per variable, removes post-deal keywords, checks scores, flags missing budget, adds `split` |

**Everyone builds their model from `master_clean.csv`** and filters only the rows where their own target exists. Imputation (e.g. median budget) is done per model, learned on the training set only.

## Notes
