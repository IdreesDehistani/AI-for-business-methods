# BootlegPictures: Predicting a Film's Outcome Before We Buy It

**AI Methods for Business, DDB Master, Amsterdam University of Applied Sciences, 2026-2027**
**Team:** Audrey (student num), Luca (student num), Idrees Dehistani (500992020), JP (student num)

---

## 1. The business problem

BootlegPictures is a streaming platform (made up for this assignment) that buys the distribution rights to finished films before they are released. Films reach us in two ways: at festivals such as Sundance, or as direct offers from agencies and directors. Every year the acquisition team looks at hundreds of them and has to make four calls for each film:

1. Should we buy it?
2. How much should we pay?
3. Should it get a cinema run first, or go straight to the platform?
4. If the film hasn't been reviewed yet, should we buy now or wait for the critics?

Today these calls are based on gut feeling and on what worked in the past. Our goal is to replace that with models that predict how a film will do, using only what we know at the moment the film is offered to us.

**Stakeholder:** the BootlegPictures acquisition team.

## 2. Main research question

**For a film offered to us, what commercial outcome should we expect, and how should that change our bid and release plan?**

### Answer

<!-- TO BE WRITTEN: answer to the main research question (one teammate will add this) -->

## 3. Sub-questions

Each team member owns one sub-question and builds the full pipeline for it: features, a transformer step with SVD, three models (a baseline, a random forest and a neural network), evaluation and explainability.

| # | Sub-question | Target | Type | Films | Decision it supports | Owner |
|---|---|---|---|---|---|---|
| SQ1 | How much will the film earn? | `log_revenue`, the log of worldwide box office | Regression | 5,118 | Bid ceiling, for example at most X% of predicted revenue | Audrey |
| SQ2 | Will the film lose money in cinemas? | `flop` = 1 if worldwide box office is below the production budget | Classification | 3,221 | Bid less or skip cinemas when the flop risk is high | Luca |
| SQ3 | Will critics like the film? | `critics_positive` = 1 if metascore is 61 or higher | Classification | 8,000 | For films offered before any reviews exist: buy now or wait | Idrees |
| SQ4 | Will audiences like the film? | `userscore`, the Metacritic user score (0 to 10) | Regression | 6,773 | How strongly to promote the film on the platform after its cinema run | JP |

A metascore of 61 is where Metacritic's "generally favorable" range starts, which is why we use it as the cutoff for SQ3.

## 4. Why this needs machine learning

The acquisition team decides film by film, so it needs a prediction for each film, not a group average. Descriptive statistics can tell us that "family films earn more in winter on average", but that says nothing about the specific film on the table.

A film's outcome depends on many weak signals at once: budget, the director's and cast's track record, studio, genre, runtime, age rating, release season and, for some questions, what critics wrote about it. No single one of these is strong on its own (for example, every individual correlation with `flop` is below 0.2), and some effects are not linear (mid-budget films flop most often). A model is needed to combine them. Critic reviews and plot summaries are free text, so we also need a transformer to turn them into numbers before any model can use them.

## 5. Data and approach

### 5.1 Data

We combined the Metacritic dataset with the box office sales data from Brightspace. Films were matched on a cleaned title plus release year (one year of difference allowed), and duplicates were removed. We kept films from 2000 to 2019. We left out 2020 and 2021 because COVID closed cinemas and would distort every money-related target. The result is `master_clean.csv`, with 8,000 films. Every sub-question starts from this file and keeps only the films where its own target is known.

| Step | Owner |
|---|---|
| Sales money columns, outliers, first target definitions | Luca |
| Sales film information: release date and season, genre, runtime, creative type, keywords | Audrey |
| Metacritic categories: rating, studio (major or independent), genre, director, cast | Idrees |
| Matching sales and Metacritic films, cleaning plot summaries | JP |
| Master table (`master_clean.csv`): merging everything, removing duplicates, adding the split and the targets | Idrees |
| Shared features: director and cast history, budget, genres | Luca |
| Critic review cleaning and embeddings | JP and Luca |

### 5.2 Time-based split

We split by release year, because BootlegPictures will always use the model on films newer than the ones it learned from:

| Set | Years | Films |
|---|---|---|
| Train | 2000 to 2013 | 5,194 |
| Validation | 2014 to 2016 | 1,487 |
| Test | 2017 to 2019 | 1,319 |

Imputation, scaling, encoding and SVD are learned on the training films only. Hyperparameters are chosen on the validation years. Each model is then retrained on train plus validation and evaluated on the test years once, at the end.

### 5.3 What the models are allowed to see

A model may only use information that exists when the film is offered to us. Anything known only after release would leak the answer.

| Allowed as input | Not allowed as input |
|---|---|
| Production budget (log scale) with a `budget_missing` flag | Domestic, international and worldwide box office |
| Genre, creative type, keywords (post-deal keywords removed) | Opening weekend, theatre count, average run per theatre |
| Studio type, and director and cast history (only films released earlier) | User score (except as the SQ4 target) |
| Runtime, age rating, release season | Awards, Oscar keywords, "Video-on-Demand release" keywords |
| Metascore, critic review text and the spread of critic scores (SQ1, SQ2 and SQ4 only, see below) | Number of critic reviews, because it grows after a wide release |
| | `year`, because the model is used on future years and would just extend a past trend |
| | `has_summary` and `cast_missing`, because their share changes so much between periods that they partly encode the year |

**Timing assumption.** SQ1, SQ2 and SQ4 assume the film is offered after its festival premiere, when the first critic reviews are out. SQ3 is for films offered before any critic has seen them, so it never uses metascore, review text or critic score spread. Its target is built from those, and they don't exist yet at that point.

**Review leakage rule.** Reviews published more than 7 days after release are dropped, because a late review can mention how the film did at the box office. Our data doesn't have festival dates, so reviews up to 7 days after release and the final metascore stand in for what the team would know at the festival. This makes SQ1, SQ2 and SQ4 slightly optimistic, and we report it as a limitation.

## 6. Results per sub-question

### 6.1 SQ1: How much will the film earn?

<!-- TO BE WRITTEN BY AUDREY: Audrey's question -->

### 6.2 SQ2: Will the film lose money in cinemas?

<!-- TO BE WRITTEN BY LUCA: Luca's question -->

### 6.3 SQ3: Will critics like the film? (Idrees)

**The question.** Some films are offered to us before any critic has reviewed them. If we wait for the reviews, a competitor might buy the film first. If we buy early, we risk paying for a film the critics will dislike. SQ3 predicts, using only what is known before the reviews, whether critics will rate the film "generally favorable" (metascore of 61 or higher).

**Features.** Budget and a missing-budget flag, runtime, season, age rating, creative type, studio type (major or independent), genre, whether the film is in a foreign language, and the track record of the director and the lead actor. The track record is the average metascore of their earlier films only, so the model never sees the future. When someone has no earlier film in our data, we fill in the training median and add a "no history" flag.

We also embedded the plot summaries with DistilBERT and reduced them to 20 components with SVD. With the logistic regression, adding the text raised validation F1 only from 0.714 to 0.717, and summaries are missing for up to two thirds of the newer films. We therefore left the text out of the final model.

**Models.** A logistic regression as the baseline, a random forest and a Keras neural network, all tuned on the validation years. The random forest had the best validation F1 (0.731), so it is the model we chose and explain.

**Results on the test years (2017 to 2019), never seen during training or tuning:**

| Model | Accuracy | F1 | Precision | Recall | ROC-AUC |
|---|---|---|---|---|---|
| Always predict "not liked" | 0.456 | 0.000 | n/a | n/a | n/a |
| Logistic regression (baseline) | 0.729 | 0.755 | 0.742 | 0.769 | 0.797 |
| **Random forest (chosen)** | **0.726** | **0.743** | **0.758** | **0.728** | **0.797** |
| Neural network | 0.732 | 0.758 | 0.746 | 0.770 | 0.797 |

All three models end up very close on the test years, and the neural network comes out slightly ahead. We still report the random forest, because we chose it on validation before looking at the test set, and picking a winner afterwards would be cheating. The fact that all three land in the same place tells us the result is stable, not a lucky model.

**What drives the prediction.** SHAP on the test films shows that genre carries the most weight, followed by the director's track record, and then creative type, studio type and age rating at about the same level. Budget, the lead actor's history and release season matter much less. Genre is made of 24 columns added together, which partly explains why it comes out on top as a group.

**Answer to SQ3.** Yes, we can predict critics' reactions before any reviews exist, well enough to support the decision. On films the model had never seen, it reaches an F1 of 0.743. When it says "critics will like this film", it is right about 76% of the time, and it finds about 73% of the films that do end up with good reviews.

**Recommendations for the acquisition team:**

| Situation | Liked by critics (train) | Liked by critics (test) | What to do |
|---|---|---|---|
| All films (base rate) | 41% | 54% | |
| Director's earlier films average 70 or more | 73% | 78% | Buy early, the risk is low |
| Director's earlier films average below 50 | 16% | 17% | Wait for the reviews |
| No director history, independent documentary | 72% | 89% | Buy early |
| No director history, major-studio action film | 23% | 11% (only 28 films) | Wait for the reviews |

The 70 and 50 cutoffs are round numbers we chose before looking at either split, and train and test agree on all of them. For Joker (2019), which the model predicted as "not liked", our counterfactual analysis found no change in release season, runtime or age rating that flips the prediction. When every feature was allowed to change, all five counterfactuals needed a director with a much stronger track record (an average of 76 to 90 instead of 53). The cut of a finished film is locked anyway. So, at least for films like this one, critics' reactions are mostly decided by who made the film and what kind of film it is, and that is where the team should look before buying early.

**Limitations.**
- **Drift:** 41% of the training films were liked by critics against 54% of the test films. A model trained on older films tends to under-predict positive reviews for the newest ones, and the higher share of positives also makes test F1 look a bit better than it would on older years.
- **Missing history:** our data starts in 2000, so a director's earlier career is invisible. Some of the "no history" films are not real debuts.
- **Missing budgets:** the budget is missing for 51% of the training films and 68% of the test films. For those films the model only knows the budget is unknown, not what it was.
- **Correlation, not cause:** SHAP shows what the model uses, not what makes critics like a film. A strong director history predicts good reviews in our data, it does not guarantee them.

### 6.4 SQ4: Will audiences like the film?

<!-- TO BE WRITTEN BY JP: JP's question -->

## 7. Summary of chosen models (test years 2017 to 2019)

| Sub-question | Type | Chosen model | Test result |
|---|---|---|---|
| SQ1 How much will the film earn? | Regression | Random forest | RMSE (log) 1.928, R² 0.668 |
| SQ2 Will it lose money in cinemas? | Classification | Random forest | F1 0.484, ROC-AUC 0.752 |
| SQ3 Will critics like the film? | Classification | Random forest | F1 0.743, ROC-AUC 0.797 |
| SQ4 Will audiences like the film? | Regression | Neural network | MAE 0.834, R² 0.179 |

Every model was chosen on the validation years before the test set was used.

## 8. Files and how to run them

| Notebook | Contents |
|---|---|
| `01_cleaning_eda.ipynb` | Matching the two datasets, cleaning, master table, shared features, then the EDA for each sub-question |
| `02_features.ipynb` | Critic review and plot summary embeddings (transformers), SVD, and the feature set for each sub-question |
| `03_models.ipynb` | Baseline, random forest and neural network for each sub-question, tuning on validation, evaluation on test, and a summary table |
| `04_explainability.ipynb` | SHAP, ALE and counterfactuals (DiCE) for each chosen model, plus recommendations |

**To run:** put the data files (the Brightspace Metacritic file, the sales file and the critic reviews file) in the `data/` folder next to the notebooks' folder. Open the notebooks from their own folder and run them in order, 1 to 4, using Restart and Run All. The first run of notebook 2 downloads the transformer models and embeds about 150,000 reviews, which is slow without a GPU. Cached embeddings are reused when they are already in `data/`.

## 9. Code marking

Every code cell starts with its author's marker: `# Author: Audrey`, `# === LUCA ===`, `#Idrees (Ai-Assisted, Claude)` or `# === JP ===`. Cells drafted with help from an LLM are marked as such, and code adapted from the course tutorials names the tutorial, as the module guide requires. A few cells that only connect the notebooks to each other are marked `# === INTEGRATION | LLM-generated (Claude Code) ===`.
