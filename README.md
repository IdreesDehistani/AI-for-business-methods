# BootlegPictures — Release Strategy Prediction

## Business problem
BootlegPictures is a streaming service releasing ~30 films/year. For each film it must decide:
**cinemas or straight-to-platform**, and if cinemas, **which season** and **domestic vs. worldwide**.
These calls are currently made on gut feeling — risky, since a film needs ~2× its budget in cinemas
to profit and half of all films don't.

**Stakeholder:** BootlegPictures' distribution team.

**Business question:** Should a film go to cinemas, and if so, in which season, and should it focus on
the domestic market or release worldwide?

## Targets
| Owner | Target | Type | What it measures |
|---|---|---|---|
| Audrey | `profitable` (worldwide ≥ 2× budget) | Classification | Does the film earn back all its costs? |
| Luca | `flop` / `roi` | Regression / Classification | How much return it makes |
| JP | `opening_weekend` (log) | Regression | How big the first weekend is |
| Idrees | `international_share` (intl ÷ worldwide) | Classification | Where the money comes from |

## Sub-questions
| # | Question | Target | Decision it informs |
|---|---|---|---|
| Q1 | Will the film make a profit in cinemas? | `profitable` | Cinemas vs. platform (upside) |
| Q2 | Will the film flop (earn < budget worldwide)? | `flop` | Cinemas vs. platform (downside risk) |
| Q3 | How much will it earn opening weekend? | `opening_weekend` | Which season gives the strongest start |
| Q4 | Will > half of worldwide box office come from outside domestic? | `mostly_international` | Home market vs. worldwide |

## Work split & cleaning tasks
| Owner | File | Columns | Cleaning |
|---|---|---|---|
| **Luca** | `sales.xlsx` | Money: worldwide/international/domestic box office, production_budget, opening_weekend | Drop films with no budget/box office. Flag impossible values (0, negative, intl > worldwide). Find outliers (IQR, per Tutorial 1). Build the 4 targets: `profitable`, `roi`, `log_opening_weekend`, `international_share`. |
| **Audrey** | `sales.xlsx` | Film info: year, release_date, genre, runtime, theatre_count, avg run per theatre, url, creative_type, keywords | Parse "January 12th" + year into a real date → derive `season`. Check missing genre/runtime. Flag 2020–21 (COVID). |
| **Idrees** | `metaClean43` | Categories: studio, rating, genre, director, cast, RelDate | Strip `"\| "` prefix from ratings, group into G/PG/PG-13/R/other. Build studio → major/independent map (merge variants, e.g. "Warner Bros." / "Warner Bros. Pictures"). Drop metascore, userscore, awards as features. |
| **JP** | Both | Text + join: title, summary, and the match between files | Normalise titles (lowercase, strip punctuation). Match on title + year (±1). Handle duplicates/remakes, report match count. Clean summary, add `has_summary` flag (transformer-ready). |

## Notes

