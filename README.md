# Predicting Overpriced Rental Listings

**Can you tell, from the listing alone, whether an apartment is priced above its local market?**

A classification project on ~96,000 U.S. rental listings. Each listing is labeled `above_market` when its rent is higher than the median rent for the same **county and bedroom count**. The model then has to predict that label from what a renter can see: size, layout, location, pet policy, amenities and photos. Price is never a feature.

> **Result:** a tuned Gradient Boosting model labels listings correctly **74.0%** of the time (ROC-AUC **0.820**) on apartment buildings it never saw in training, vs. 53.8% for guessing. The strongest signal is **size relative to similar units in the same county**; amenities barely matter.

## Results (location-grouped test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (baseline, 37 features) | 71.3% | 0.681 | 0.710 | 0.695 | 0.778 |
| Logistic Regression + area-relative features | 72.6% | 0.691 | 0.733 | 0.712 | 0.793 |
| Decision Tree (tuned) | 71.1% | 0.677 | 0.714 | 0.695 | 0.776 |
| Random Forest (tuned) | 73.4% | 0.708 | 0.721 | 0.714 | 0.813 |
| **Gradient Boosting (tuned, final)** | **74.0%** | **0.727** | 0.702 | **0.714** | **0.820** |
| *Majority-class baseline* | *53.8%* | | | | |

The final model was picked by ROC-AUC, the criterion fixed before any results came in. All tuning used 5-fold `GroupKFold` on training locations only.

![ROC curves](images/roc_curves.png)

**Turning it into a feature.** A listing site could show a "priced above similar units nearby" badge only when the model's probability is at least 0.70. At that cut-off 81% of badges are correct and about half of all above-market listings get one.

| Threshold | Listings flagged | Precision | Recall |
|---|---|---|---|
| 0.5 | 44.6% | 0.727 | 0.702 |
| 0.6 | 35.8% | 0.769 | 0.596 |
| **0.7** | **27.6%** | **0.811** | **0.486** |
| 0.8 | 17.8% | 0.871 | 0.335 |

## Key finding: the first "best" model was memorizing buildings

An unpruned Decision Tree scored **77.3%** on a standard random train/test split, well above Logistic Regression's 70.7%. It also scored 98.7% on its own training data, which made the test number suspicious.

The cause: whole apartment complexes share one coordinate pair, so **97.4% of test listings sat at a location the model had already seen in training**. When I re-split with `GroupShuffleSplit` so every location sits entirely in train or entirely in test, the tree fell to **64.0%**. Logistic Regression held at **71.3%**.

![Test accuracy on a random split vs. a location-grouped split](images/random_vs_grouped_split.png)

| Model | Random split | Location-grouped split | Change |
|---|---|---|---|
| Logistic Regression | 70.7% | **71.3%** | +0.6 pts |
| Decision Tree (depth 10) | 72.6% | 70.0% | −2.6 pts |
| Decision Tree (unpruned) | 77.3% | 64.0% | −13.4 pts |
| *Majority-class baseline* | *51.7%* | | |

The random split rewards memorizing a building. The grouped split measures what matters: how well the model judges a listing in a building it has never seen. Every result above uses it. The final model still scores 80.0% on a random split, so the 5.9-point gap (vs. 13.4 for the unpruned tree) is why 74.0% is the number I report.

## What drives "above market"

![Permutation importance of the final model](images/permutation_importance.png)

**Being large for the area.** In the final model, shuffling `sqft_vs_area` (square feet ÷ the training median for the same county and bedroom count) drops test ROC-AUC by 0.122, five times more than any other feature.

**Space per bedroom, not perks.** `square_feet` is the strongest push toward above market (+1.20 per standard deviation) and `bedrooms` the strongest push away (−1.15). At a fixed size, more bedrooms means smaller rooms. Within every bedroom count, above-market units are larger (2-bedroom median: 1,108 vs. 948 sq ft).

![Square footage of above- vs. at/below-market listings by bedroom count](images/size_by_bedrooms.png)

**The amenity surprise.** I expected more amenities to mean higher rent. The number of amenities has essentially zero correlation with being above market (r = −0.015). Building-level amenities (Doorman, Elevator, Luxury) lean above market, while everyday ones (AC, Dishwasher) lean below. One explanation: budget listings advertise basic appliances to stand out, so the amenity list describes *how the listing is written* more than the unit itself.

![Change in % above market when an amenity is listed](images/amenity_lift.png)

![Logistic regression confusion matrix and strongest coefficients](images/logreg_confusion_coefficients.png)

## Approach

1. **Cleaning** (99,492 → 96,436 listings, 96.9% kept): removed exact duplicates and re-posted listings, kept apartments only, converted weekly prices to monthly, and removed price/size outliers with a 3 × IQR fence. The usual 1.5 × IQR rule would have deleted thousands of legitimate listings in expensive markets.
2. **County lookup:** the data has no county column, so latitude/longitude are matched offline with `reverse_geocoder` (99.4% matched to 816 counties).
3. **Target:** `above_market` = rent above the county + bedroom-count median, falling back to the state median when a group has fewer than 10 listings (6.3% of listings). Classes split 48/52, so no resampling.
4. **Features:** 37 renter-visible columns. `price` and `benchmark` are excluded because the target is computed from them (leakage).
5. **Area-relative features:** four features such as `sqft_vs_area`, computed inside a scikit-learn `Pipeline` so the area medians come from training rows only.
6. **Evaluation:** `GroupShuffleSplit` on the coordinate pair (80/20), hyperparameters tuned with grouped 5-fold CV, then Logistic Regression, Decision Tree, Random Forest and Gradient Boosting compared on accuracy, precision, recall, F1 and ROC-AUC.

## Limitations

- The listings are from 2018–2019, so rents would need refreshing before real use.
- The benchmark is a within-dataset median, not HUD Fair Market Rents.
- There is no data on unit condition, floor or renovation, which likely explains much of the remaining error.
- Many listings share city-level coordinates, so "location" is coarse for some rows.

## Repository

```
├── Arriaga_Final_Project.ipynb   the whole project, end to end (outputs saved)
├── images/                       charts used in this README
├── requirements.txt
└── data/                         not tracked (see below)
```

## Run it yourself

Requires Python 3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**Get the data:** download the zip (9.8 MB) from the [UCI dataset page](https://archive.ics.uci.edu/dataset/555/apartment+for+rent+classified). Extract `apartments_for_rent_classified_100K.7z` with [7-Zip](https://www.7-zip.org/) and put the CSV at `data/apartments_for_rent_classified_100K.csv`.

Then run all cells of `Arriaga_Final_Project.ipynb`.

## Data and credits

- **Dataset:** *Apartment for Rent Classified* [Dataset]. (2019). UCI Machine Learning Repository. https://doi.org/10.24432/C5X623. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Listings were collected December 2018 to December 2019.
- **Course:** capstone for CS 4412 Data Mining, Kennesaw State University, Fall 2026.
- **AI usage:** Claude (Anthropic) helped draft plotting and pipeline code (including the `AreaRelativeFeatures` transformer and grid-search setup) and suggested the county lookup, the 3 × IQR fence and the location-overlap check. Problem framing, cleaning and feature decisions, and every interpretation are my own. Details are credited at the end of the notebook.

**Author:** Jorge Arriaga
