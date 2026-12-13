# BootlegPictures — Film Acquisition Prediction

## Business problem
BootlegPictures is a streaming platform that buys distribution rights to finished films before general release, either at festivals such as Sundance or through direct offers from agencies and directors. Each year its acquisition team reviews hundreds of films. For each film it must decide **whether to buy**, **how much to pay**, **whether to give the film a cinema run first**, and, for films that skip festivals or haven't been to one yet, **whether to buy early, before the critics' reviews come out**. Today these calls rely on gut feeling and past purchases. We build models that predict a film's outcome from what is known when it is offered to us, sometimes before any critic has reviewed it.

**Stakeholder:** BootlegPictures' acquisition team.

**Main question:** For a film offered to us, what commercial outcome should we expect, and how should that change our bid and release plan?

## Sub-questions and targets
Each team member owns one target. Film counts are Metacritic films matched to sales data, 2000–2019 (from `master_clean.csv`).

| # | Sub-question | Target (y) | Model type | Films | Decision it drives |
|---|---|---|---|---|---|
| 1 | How much will the film earn? | `log_revenue` = log(worldwide box office) | Regression | 5,118 | Bid ceiling, e.g. at most X% of predicted revenue |
| 2 | Will it lose money? | `flop` = worldwide box office < production budget | Classification | 3,221 | If P(flop) is above a threshold, bid less or skip cinemas and release straight to streaming |
| 3 | Will critics give it a positive review? | `critics_positive` = metascore ≥ 61 (Metacritic's "generally favorable" range) | Classification | 8,000 | For films offered before any reviews exist: buy it now, or wait for the reviews |
| 4 | Will audiences like it? | `userscore` = Metacritic user score (alternative: opening weekend, ~6,600) | Regression | 6,773 | How strongly to promote the film on the platform after the cinema window |

All models use the agreed time split: **train 2000–2013, validation 2014–2016, test 2017–2019**. 2020–2021 are excluded because of COVID. The `split` column in `master_clean.csv` already holds this. Hyperparameters are chosen on the validation years, and the test years are used once, for the final evaluation.

## Why this needs machine learning
The decision is made per film, so it needs a per-film prediction, not a group average.

- **Statistics alone:** "Family films earn $X on average in winter." This describes past groups and says nothing specific about a new film.
- **Our models:** a prediction for this specific film, combining its budget, director and cast track record, studio, genre, runtime, rating, release season, metascore and the text of its critic reviews. Each of these signals is weak on its own (for example, every single correlation with `flop` is below 0.2) and some effects are not linear (mid-budget films flop most often), so they have to be combined by a model.

The critic reviews and plot summaries need a transformer to turn them into numbers, which is itself a reason the problem cannot be solved with descriptive statistics.

## Inputs and leakage rules
A model may only use information available when the film is offered to us. Anything known only after release would leak the answer (the model would see information it cannot have in practice).

| Allowed inputs (x) | Not allowed as inputs |
|---|---|
| Production budget (log scale, + `budget_missing` flag) | User score (except as the target of model 4) |
| Genre, creative type, keywords (post-deal keywords removed) | Opening weekend |
| Studio, plus director and cast **history** (only films released strictly earlier) | Theatre count, average run per theatre |
| Runtime, age rating, release season | Domestic, international or worldwide box office |
| Metascore, assuming critics review the film at the festival before the deal | Awards, Oscar keywords, "Early / Simultaneous VOD release" keyword |
| **Critic review text** (transformer embeddings, reduced with SVD) | Number of critic reviews (grows after release: a wider release gets more reviews) |
| Spread of critic scores (`critic_score_std`) | `year` (the model is used on future years; it makes a model extrapolate a past trend) |
| | `has_summary`, `cast_missing` (their share changes a lot between periods, so they partly encode the year) |

**Exception for model 3:** metascore, critic review text and `critic_score_std` are not allowed as inputs, because the target is built from them and they don't exist yet for films offered before any reviews. Model 3 uses the plot-summary text (transformer + SVD) instead.

**Review leakage rule:** critic reviews published more than 7 days after release are dropped, because a late review can mention how the film did at the box office. Undated reviews are kept under the festival assumption (a limitation we report).

In `master_clean.csv` the columns needed to build targets but never allowed as inputs are listed in `LEAKAGE_COLS`: worldwide, domestic and international box office, opening weekend, user score, and the targets themselves.

## Data and cleaning
| Step | Owner | File | What |
|---|---|---|---|
| Sales money columns + targets | Luca | `LA_sales_money_cleaning.ipynb` | Impossible values, outliers, time split, first target definitions |
| Sales film info | Audrey | `AI_methods_Cleaned_Audrey.ipynb` | Release date → season, genre, runtime (60–240 rule), creative type, keywords |
| Metacritic categories | Idrees | `metacritic_eda_cleaning_idrees.ipynb` | Rating, studio (major/independent), genre, director, cast |
| Join + text | JP | `JP_Movie_Data_Cleaning_and_Matching.ipynb` | Title matching on title + year (±1), summary cleaning, `has_summary` |
| **Master table** | Idrees | `02_master_cleaning_idrees.ipynb` → `master_clean.csv` | Merges the above, removes duplicate films, keeps 2000–2019, one column per variable, removes post-deal keywords, checks scores, flags missing budget, adds `split` and the targets (`critics_positive` is built in `03_features_idrees.ipynb`) |
| Critic review embeddings | JP | `shared_reviews_jp.ipynb` | Review cleaning, 7-day leakage rule, DistilBERT embeddings |

**Everyone builds their model from `master_clean.csv`** and filters only the rows where their own target exists. Imputation (e.g. median budget), scaling, encoding and SVD are learned on the training set only.

## Model notebooks (one pipeline per member)
Every member does their own feature engineering, Hugging Face transformer step, SVD, three models (baseline, random forest, neural network), evaluation and explainability (SHAP + counterfactuals) for their own target.

| Member | Target | Notebooks |
|---|---|---|
| Audrey | `log_revenue` | *(to add)* |
| Luca | `flop` | `01_LUCA_shared_features_v3.ipynb` (features, director/cast history) → `01b_LUCA_review_embeddings_v3.ipynb` (MiniLM review embeddings + SVD) → `02_LUCA_flop_models_v3.ipynb` (models, evaluation, SHAP, counterfactuals) |
| Idrees | `critics_positive` | `03_features_idrees.ipynb` → `04_text_svd_idrees.ipynb` → `05_models_idrees.ipynb` |
| JP | `userscore` | `shared_reviews_jp.ipynb` → *(to add)* |

## Code marking
Every code cell starts with the author's name, e.g. `# === LUCA ===`. Cells drafted with help from an LLM are also marked `LLM-assisted (Claude)`, and code adapted from the course tutorials cites the tutorial, as the module guide requires.

## Data
The raw and cleaned data files (Brightspace Metacritic and sales data) are **not** part of this repository. Place them in the same folder as the notebooks to run them.
