# BootlegPictures: Predicting a Film's Outcome Before the Company Buys It

**AI Methods for Business, DDB Master, Amsterdam University of Applied Sciences, 2026-2027**
**Team:** Audrey (student num), Luca (student num), Idrees Dehistani (500992020), JP (student num)

---

## 1. The business problem

BootlegPictures is a streaming platform (made up for this assignment) that buys the distribution rights to finished films before they are released. Films reach the company in two ways: at festivals such as Sundance, or as direct offers from agencies and directors. Every year the acquisition team looks at hundreds of them and has to make four calls for each film:

1. Should the company buy it?
2. What should the buy plan be, and how much should the company pay?
3. Should it get a cinema run first, or go straight to the platform?
4. If the film hasn't been reviewed yet, should the company buy now or wait for the critics?

Today these calls are based on gut feeling and on what worked in the past. Our goal as consultants is to replace that with models that predict how a film will do, using only what the company knows at the moment the film is offered.

**Stakeholder:** the BootlegPictures acquisition team.

## 2. Main research question

**For a film offered to BootlegPictures, what commercial outcome should the company expect, and how should that change the buy plan and release plan?**

### Answer

<!-- TO BE WRITTEN: answer to the main research question (one teammate will add this) -->

## 3. Sub-questions

Each team member owns one sub-question and builds the full pipeline for it: features, a transformer step with SVD, three models (a baseline, a random forest and a neural network), evaluation and explainability.

| # | Sub-question | Target | Type | Films | Decision it supports | Owner |
|---|---|---|---|---|---|---|
| SQ1 | How much will the film earn? | `log_revenue`, the log of worldwide box office | Regression | 5,118 | Price limit in the buy plan, for example at most X% of predicted revenue | Audrey |
| SQ2 | Will the film lose money in cinemas? | `flop` = 1 if worldwide box office is below the production budget | Classification | 3,221 | Offer less in the buy plan or skip cinemas when the flop risk is high | Luca |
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

A model may only use information that exists when the film is offered to the company. Anything known only after release would leak the answer.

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

### 6.1 SQ1: How much will the film earn? (Audrey)

**In short:** a film's revenue can be predicted roughly, but not precisely. The model explains about two thirds of the differences in revenue between new films (R² 0.67), but for a single film it is typically about 2.7 times off. That is not enough for an exact forecast, but it is enough to set a safe maximum price, especially when the production budget is known.

**Why this matters for BootlegPictures.** Every offer starts with one question: what is this film worth? Without an estimate of its revenue, the acquisition team cannot tell whether a price is reasonable. That's why I predicted each film's worldwide box office from what is known at the moment it is offered. A few blockbusters earn hundreds of millions while most films earn very little, so the model predicts the *log* of revenue. 5,118 films have a known box office.

**What the model looks at.**

| Group | Features |
|---|---|
| Money | Budget (log scale) and a flag for a missing budget |
| The film | Genre, runtime |
| Critics | Metascore, number of critic reviews, 20 review components |
| People | Director and cast experience, from earlier films only |

The review components come from JP's DistilBERT embeddings of the critic reviews, which I standardised and reduced with SVD, fitted on the training films only. I also tried components from the plot summaries, but they made the validation error worse, so I left them out. In total, the model uses 53 features.

An important lesson came from the experience features. My first version counted all of a director's or actor's films, including ones released *after* the film itself. That is leakage: the model would use information BootlegPictures cannot know yet. After counting only earlier films, these features became weaker, but honest.

**Choosing the model.** I trained Ridge regression as a baseline, a random forest and a neural network (a scikit-learn MLP with layers of 128 and 64 neurons), and tuned each on the validation years. For the network, the loss per epoch showed the lowest validation loss at epoch 253. I picked the model with the lowest validation error, the random forest, before looking at the test set.

| Model | Validation RMSE | Test RMSE (log) | Test R² | Within factor 2 | Typical error |
|---|---|---|---|---|---|
| Ridge regression (baseline) | 1.781 | 1.934 | 0.666 | 35.7% | 2.78× |
| **Random forest (chosen)** | **1.747** | **1.928** | **0.668** | **36.7%** | **2.70×** |
| Neural network | 1.752 | 1.983 | 0.649 | 37.0% | 2.75× |

*Within factor 2: the prediction lies between half and double the real revenue.*

The differences between the models are small. A more complex model doesn't help much here, because the model has no information about what really drives a hit: marketing, the number of cinemas, competition or word of mouth.

**The budget makes the difference.**

| Random forest, test films | Films | Test RMSE (log) | R² | Within factor 2 | Typical error |
|---|---|---|---|---|---|
| Budget known | 412 | 1.34 | 0.53 | 49% | 2.0× |
| Budget missing | 564 | 2.26 | 0.19 | 28% | 3.9× |

Without a budget, the model is almost twice as often far off. This is a real problem for the newest films: 58% of the test films have no known budget, against 27% of the training films.

**What drives the prediction.**

| Variable (SHAP, 200 test films) | Average impact |
|---|---|
| Budget known or missing | 0.82 |
| Size of the budget | 0.69 |
| Number of critic reviews | 0.67 |
| What critics write (20 review components together) | 0.40 |
| Metascore | 0.04 |
| Genre (all genres together) | 0.03 |
| Director experience | 0.01 |

What surprised me most: *how many* critics write about a film matters much more than *how positive* they are. Genre and director experience looked important in the EDA, but once the model knows the budget, they add almost nothing. Big-budget films are often action or animation films, so the budget already carries that information.

**What would have to change? (counterfactual)** For *The Belko Experiment*, predicted at $2.7M, I asked what would have to change to double the prediction to $5.5M.

| | Budget | Metascore | Critic reviews | Predicted revenue |
|---|---|---|---|---|
| Original film | $5.0M | 44 | 19 | $2.7M |
| More reviews, lower budget | $3.3M | 44 | 27 | $6.9M |
| More reviews, higher Metascore | $5.0M | 61 | 29 | $8.4M |
| Much bigger budget (not realistic) | $90.4M | 44 | 19 | $72.4M |

The smallest changes all add critic reviews. A small film like this is held back mostly by the limited attention of critics, not by its quality.

**From prediction to maximum price.** Because a single prediction can be far off, BootlegPictures should not pay based on the prediction itself. I lowered the prediction by the 25th percentile of the validation errors. This gives a careful estimate of about a third of the prediction (0.32×). The maximum price is a share of that careful estimate; I use 20% as an example, but the share is a business choice. On the test films, 73.4% earned at least the careful estimate.

| Film | Predicted | Careful estimate | Maximum price (20%) | Actual revenue |
|---|---|---|---|---|
| Fifty Shades Darker | $92.2M | $29.6M | $5.9M | $381.4M |
| Suspiria | $38.6M | $12.4M | $2.5M | $7.0M |

For *Fifty Shades Darker*, paying the maximum price would have been very safe. *Suspiria* earned less than its careful estimate, so the maximum price protects against most errors, but not all of them.

**Recommendations.**

1. **Ask the seller for the production budget before making an offer.** It is the single most useful piece of information.
2. **Treat the maximum price as a limit, not as the price to offer.**
3. **Choose the share carefully.** A share lower than 20% means less risk, but also more films lost to other buyers.

**Limitations.**

- **The number of critic reviews** partly reflects how widely a film is released, not just the film itself. More reviews would not automatically make a film earn more.
- **Missing budgets** make the newest films much harder to predict.
- **Big hits are underestimated.** *Hotel Transylvania 3* was predicted at $125M, but earned $528M.
- **SHAP and the counterfactuals** show what the model uses, not what causes a film to earn more.

### 6.2 SQ2: Will the film lose money in cinemas?

The question. Once a film's festival reviews are out, the acquisition team has to decide how much to bid and whether the film gets a cinema run or goes straight to our platform. A cinema run costs money, and if the film earns less than it cost to make, that money is lost. SQ2 predicts whether a film will be a flop: worldwide box office below its production budget. 3,221 films have both a budget and a box office figure, and 28% of the training films are flops.

Features. Budget (log scale, with an outlier flag), runtime, metascore, genre, creative type, studio type and the 20 largest studios, age rating, release season, and the experience and box-office track record of the director and the cast. The track record is the average worldwide box office of their earlier films only, with a "no history" flag, so the model never sees the future.

We also turned the critic reviews into numbers. Each review (at most 30 per film, only those published up to 7 days after release) was embedded with the Hugging Face model all-MiniLM-L6-v2. The review vectors were averaged per film, and SVD, fitted on the training films, reduced them to 20 components. We also added how much the critics disagree (the spread of their scores). Unlike in SQ3, the text stays in the model: without it, validation F1 dropped from 0.537 to 0.519. So the way critics write about a film adds something on top of the metascore.

Models. A logistic regression as the baseline, a random forest and a Keras neural network, all tuned on the validation years. For the network (128 neurons, dropout 0.3, batch size 32, learning rate 0.0001), the loss curve showed the validation loss rising after epoch 19, so we train it for 19 epochs. The random forest had the best validation F1 (0.537, against 0.518 for the logistic regression and 0.489 for the network) and the best validation ROC-AUC (0.771), so it is the model we chose and explain.

Results on the test years (2017 to 2019), never seen during training or tuning:

Model	Accuracy	F1	Precision	Recall	ROC-AUC
Always predict "no flop"	0.769	0.000	n/a	0.000	0.500
Logistic regression (baseline)	0.667	0.502	0.383	0.726	0.730
Random forest (chosen)	0.721	0.484	0.422	0.568	0.752
Neural network	0.716	0.522	0.427	0.674	0.759

Always predicting "no flop" gives the highest accuracy but never catches a flop, which is why F1 is our main metric. On the test years the neural network comes out slightly ahead. We still report the random forest, because we chose it on validation before looking at the test set, and switching afterwards would turn the test set into a selection set. The gaps are 2 to 4 F1 points on about 95 test flops, so a few films. All three models land in the same place, which tells us the limit is the information in the data (we have no marketing spend, competition or word of mouth), not the choice of model.

What drives the prediction. SHAP on the test films shows that, after studio type (films from the majors flop less), the metascore is the strongest single input: the risk barely changes for scores below 50 and drops sharply above 70. Taken together, the 20 review components carry the most weight as a group, followed by studio type and then the metascore. Budget has an inverted-U effect: films between roughly $1M and $25M carry the highest risk, and films above about $65M rarely flop. A strong director track record lowers the risk a little.

Answer to SQ2. Partly, but well enough to be useful. On films the model had never seen, it ranks a risky film above a safe one about 75% of the time (ROC-AUC 0.752), with an F1 of 0.484. When it warns that a film will flop, it is right 42% of the time, almost twice the 23% of test films that really flopped, and it catches almost 6 out of 10 flops (57%).

Recommendations for the acquisition team:

Situation	Flops (train films)	What to do
All films (base rate)	28%	
Metascore 80 or higher	8%	Cinema release, normal bid
Metascore below 40	36%	Bid lower or release on the platform only
Budget $1M to $20M	35%	Check the model's flop risk before planning a cinema run
Budget over $100M	8%	Flop risk is low; use SQ1 to set the bid
Major studio	21%	
Independent studio	40%	Bid lower unless the reviews are strong

We suggest flagging films at a predicted risk of 0.5 and letting the team review each flagged film, so the model screens and a person decides. If a false alarm is expensive, use 0.6: on the validation films it then flags 17% of the films and 56% of its warnings are right, but it catches only 38% of the flops. If a missed flop is expensive, use 0.4: it catches 83% of the flops but flags 59% of the films.

Our counterfactual analysis tried 5 test films that the model correctly predicted as flops. Three could be saved by a realistic change, and all three through the same lever, the critics: Thoroughbreds with a meta-score of 87 instead of 75, Detroit with 82 instead of 77, and The Kindergarten Teacher with 87 instead of 75 plus a director whose earlier films earned about $84M instead of $38M. All three were close to the threshold (risk 0.52 to 0.54). For the other two, In Dubious Battle and The Space Between Us, no nearby change flips the prediction. Even with every numeric input free, In Dubious Battle would need a budget of $181M instead of $15M and a meta-score of 93 instead of 43, and The Space Between Us a meta-score of 85 instead of 33. These films are risky in several ways at once. So the team should bid after the festival reviews are out, and treat films that stay risky under every realistic change as candidates for a platform-only release.

Limitations.

Flop definition: "box office below budget" ignores marketing costs, so it undercounts real losses. The Best of Enemies (2019) earned $10.3M on a $10M budget and doesn't count as a flop, but it almost certainly lost money.
Only films with a budget: the 3,221 films with a known budget lean towards bigger releases.
Review timing: 47% of the reviews have no date and are kept under the festival assumption, so the text features may be slightly optimistic.
Drift and a small test set: the flop rate falls from 28% (train) to 23% (test) while the average metascore rises, and the test set has only about 95 flops, so the scores can move a few points.
Correlation, not cause: SHAP and the counterfactuals show what the model uses. They don't prove that a bigger budget would make a film profitable.

### 6.3 SQ3: Will critics like the film? (Idrees)

**The question.** Some films are offered to BootlegPictures before any critic has reviewed them. If the company waits for the reviews, a competitor might buy the film first. If it buys early, it risks paying for a film the critics will dislike. SQ3 predicts, using only what is known before the reviews, whether critics will rate the film "generally favorable" (metascore of 61 or higher).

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

The question. A film that subscribers enjoy is worth more to the platform than one they switch off. SQ4 predicts how audiences will rate a film, the Metacritic user score from 0 to 10, using only what the company knows when the film is offered. 6,773 films have a user score. The score is the average of many user votes, shown with one decimal: it takes 86 different values between 0.7 and 9.7, and only about 10% are whole numbers. So it is a regression problem: missing by 0.3 points is much better than missing by 3, and the mean absolute error (MAE) shows that. For the decision, the predicted score is turned into a cut-off afterwards.

Features. Metascore, runtime, budget (log scale) with a `budget_missing` flag, release month, genre, age rating, studio type, creative type, a Sundance flag, and the track record of the director and the lead actor: how many earlier films they made and how audiences rated those films, counting only films released before this one.

We also turned the critic reviews into numbers. Each review (at most 30 per film, only those published up to 7 days after release) was embedded with DistilBERT (`distilbert-base-uncased`), used as a frozen feature extractor with mean pooling, as in Level 1 of the transformer tutorial. The review vectors were averaged per film, and SVD, fitted on the training films, reduced the 768 numbers to 20 components (70% of the variance). We also added how much the critics disagree (the spread of their scores). Plot summaries are left out, because only about a third of the newer films have one.

Models. Linear regression as the baseline, a random forest tuned with grid search, and a Keras neural network tuned with Keras Tuner's grid search. The network's lowest validation loss was at epoch 76, so the final network is trained for 76 epochs. The neural network had the best validation MAE (0.81, against 0.83 for the random forest and 0.84 for the linear regression), so it is the model we chose and explain.

Results on the test years (2017 to 2019), never seen during training or tuning:

| Model | MAE (points out of 10) | RMSE | R² |
|---|---|---|---|
| Always predict the average | 0.969 | 1.257 | -0.026 |
| Linear regression (baseline) | 0.829 | 1.112 | 0.198 |
| Random forest | 0.809 | 1.091 | 0.227 |
| Neural network (chosen) | 0.834 | 1.124 | 0.179 |

On the test years the random forest comes out slightly ahead. We still report the neural network, because we chose it on validation before looking at the test set. The gaps are 0.02 to 0.03 points, so the three models are practically tied. R² is lower than on validation (0.39) because the newer films score lower on average (6.66 in train against 6.38 in test) and vary less.

What drives the prediction. SHAP on the test films shows that the metascore matters most by far: it moves the predicted score by about 0.55 points on average. Second is the critic review text, at about 0.17 points from the 20 SVD components together, so what critics write adds something beyond their score. Then come genre (drama and documentary push the score up) and the director's track record. Release month, studio type and the Sundance flag hardly matter.

Answer to SQ4. Roughly. On films the model had never seen, it is off by about 0.8 points out of 10, against 0.97 for simply guessing the average. It works best for mixed films (5 to 7), where it is about 0.3 points too high on average. For films audiences liked (7 or higher) it is about 0.8 points too low, and for the 156 films audiences disliked (under 5) it is about 1.55 points too high. That last one is the costly mistake: those are the films the company would overpay for.

Recommendations for the acquisition team:

- Treat a film with a predicted score of 7 or higher as an audience pick: it supports a higher bid and a place in the promotion plan. On the test films, 58% of these picks were actually liked, against 35% for a random pick, and only 13 of 281 picks were disliked.
- Don't raise the bid for a film predicted just under 7 on this score alone, because the model overrates films audiences end up disliking.
- Don't count on release timing. Moving each test film to its best month raised the prediction by only 0.14 points on average. Counterfactuals for five films just under the cut-off found only small changes (a slightly different runtime or age rating). These show what the model reacts to, not what makes audiences like a film.

Limitations.

- Drift: audiences rated newer films more harshly (6.66 on average in train, 6.27 in validation, 6.38 in test), so a model trained on older films guesses a bit too high.
- Review timing: 47% of the reviews have no date and are kept under the festival assumption, so the text features may be slightly optimistic.
- Noisy target: a user score can be pulled down by a small number of very negative votes, which no feature can predict. Berlin, I Love You scored 1.5 with audiences, and the model predicted 5.5.
- Correlation, not cause: SHAP and the counterfactuals show what the model uses, not what makes audiences like a film.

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
