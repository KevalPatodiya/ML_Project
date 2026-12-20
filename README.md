# UK Used Car Price Estimator and Deal Finder

Estimate the advertised asking price of a UK used car in pounds and compare it with a seller's asking price. The project combines a Streamlit app with notebooks covering data cleaning, exploratory analysis, regression, tree tuning, blending, residual correction, and voting.

The app uses an equal-weight average of **three saved price models**. On the recorded 88,120-listing test set, that average achieved **£1,414.11 MAE** and **75.587% within 10% of asking price**. A separate soft vote assigned the price band with **94.857% accuracy**. These are notebook benchmark scores for prepared test inputs. Accuracy with partial form or batch inputs can differ.

The [latest notebook ensemble](#latest-calibrated-voting-results) averaged three calibrated XGBoost blends with **60% Decision Tree, 25% Random Forest, and 15% Extra Trees**. It reached **78.976% within 10%**, **£1,325.98 MAE**, and **95.407% price-band accuracy** on the same 88,120-listing test set. The saved-model instructions below cover this research export.

## Run the app

Use Python 3.10, 3.11, or 3.12. The model bundle was saved with scikit-learn 1.5.2, which is pinned in [requirements.txt](requirements.txt). Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python build_reference_data.py train_clean.csv
python -m streamlit run app.py
```

The second command generates `market_sample.csv.gz` for the Market view and rebuilds `reference_data.json` from the training CSV. Keep those files and [ensemble_used_car_price.joblib](ensemble_used_car_price.joblib) beside [app.py](app.py). The repository includes the model bundle, reference JSON, and training CSV. A fresh checkout needs the market sample generation step.

| App tab | What you can do |
|---|---|
| Estimate | Enter one car, compare the individual model estimates, see the voted price band, and compare the asking price with the estimate. |
| What-if | Vary a vehicle input and see how the estimate changes. |
| Market view | Compare the estimate with a sample of training listings for the same make and model. The view falls back to the same make when model coverage is sparse. |
| Batch | Upload up to 10,000 listings and download estimates. Supply at least `make`, `model`, `mileage_miles` and `reg_year`. The app fills omitted specifications from reference data where available. |
| About | View the model weights and recorded benchmark results. |

The deal indicator measures `(asking price - estimate) / estimate` around a 10% threshold. It helps screen listings for further inspection. The target is the advertised price. Condition, service history, options and accident damage can explain differences between an estimate and an individual listing.

## Data and cleaning

The original Auto Trader CSV contains **479,975 listings and 36 columns**. The notebooks use staged cleaning, and the later benchmark uses `train_clean.csv` (**352,458 × 41**) and `test_clean.csv` (**88,120 × 41**). The original CSV is needed to replay cleaning from the beginning. The app runs from the prepared data and saved bundle.

- Removed identifiers, duplicate-unit columns and price-derived inputs from the model feature set. `price_gbp` is the target and `log_price` is its transformation. Later models also exclude `price_eur`, `price_evaluation` and `is_high_value` wherever present.
- Kept used listings, inspected high-missingness rows, normalized category labels and filled gaps using comparable vehicles with broader fallbacks. Converted CO₂ from g/km to g/mile and reviewed suspicious emissions, door and seat values. Later files retain flags for fields that were imputed.
- Added vehicle age, miles per year, engine size, trim and classic flags. Later models also tested log mileage and a combined make/model feature.
- Profiled the prepared training file. Median price was **£14,492.50**, median mileage **42,096 miles**, and median age **6 years**. The file had zero missing cells, **90 exact duplicate rows**, and **237 groups with identical model inputs and different asking prices**. Previous-owner counts were imputed in **14.82%** of listings.
- Measured Spearman correlations with asking price. Registration year was **+0.755**, mileage **−0.684** and horsepower **+0.637**. In this snapshot, `vehicle_age = 2026 - reg_year`, so those two fields encode the same information.

### Cleaning audit and follow-up experiment

The original staged workflow learned some imputations before later modelling splits. A subsequent cleaner fitted imputation rules on the outer training set, then reused them on test data. The final research experiment went further and refitted the cleaner inside each of five grouped folds used to generate residual targets.

The audit found that unknown fuel plus zero CO₂ had incorrectly assigned Electric to some combustion or hybrid listings, broad horsepower fallbacks mixed ordinary and performance trims, and the ownership rules replaced recorded zeros and capped counts at seven. The corrected cleaner used stronger fuel evidence, explicit power units and trim-aware matching, preserved recorded zero-owner and plausible higher counts, and used conservative location normalization. For example, the Focus RS listing with 420 PS changed from **123 to 414 hp**, and the C63 Edition 507 changed from **195 to 500 hp**.

The corrected benchmark retained the same 88,120 test listings and original cohort restrictions. It restored 21 peer-price-filtered rows and excluded 169 training rows with normalized raw inputs matching test rows, leaving **352,310** training listings. The audit found 156 test listings matching original cleaned model inputs and zero matching vectors in the corrected run. This check covers exact inputs and cannot resolve every relisting or vehicle identity.

The corrected workflow improved data quality and the validation procedure. Its Lasso ensemble moved from **£1,414.64 to £1,417.37 MAE** and **75.555% to 75.537% within 10%**, while RMSE fell from **£10,903.14 to £10,888.12**. This was too small and mixed a result to justify replacing the app artifact. The newer cleaner and refits were evaluated as local experiments.

## Model development

The following validation results belong to their respective notebooks and splits. Their scores should be compared within each experiment family.

| Experiment | Recorded observation |
|---|---|
| Linear regression and Ridge | OLS reached £2,180.20 validation MAE. Log-price Ridge reached £1,610.46 MAE and £12,257.21 RMSE on the same notebook split. The log target improved the linear baseline, while raw-price Ridge, polynomial features, SGD, text encoding and TruncatedSVD did not beat it on MAE. |
| Decision Tree tuning | On the repository notebook's historical split, MAE improved from £2,795.99 for the basic tree to £2,144.36 with the tuned one-hot tree. CountVectorizer reached £2,092.77 in that standalone comparison. The training–validation gap still indicated overfitting. |
| Rebuilt grouped Ridge benchmark | Added log mileage and a combined make/model feature and ran feature ablations. MAE moved from £1,789.08 for baseline log-price Ridge to £1,764.78 after feature selection. Age × log mileage and battery capacity added little or worsened the comparison. Removing emission class improved MAE by £3.40 while increasing RMSE. |
| Random Forest, Bagging and Pasting | The tuned forest reached £1,802.16 validation MAE compared with £1,850.26 for the baseline forest. Tuned Bagging and Pasting reached £2,433.22 and £2,406.25. The forest led on MAE among the tree ensembles in that notebook. |
| Extra Trees and standalone boosting | Extra Trees tuning worsened MAE from £2,001.19 to £2,232.13 on the Random Forest notebook split. Tuned AdaBoost had better RMSE there (£19,413.52) but £2,630.02 MAE. Standalone Gradient Boosting improved after tuning (£3,093.86 to £2,699.98 MAE), with the tuned forest still ahead. |
| Historical Extra Trees/Ridge blend and stacking | In the ensembling notebook, the 60,000-row base-model experiment gave £2,011.21 MAE for an Extra Trees/Ridge blend and £2,183.11 for a four-model Ridge stack. The stack had lower RMSE (£15,475.21 vs £15,648.55). Full-training refits and tuning a 70/30 blend brought MAE to £1,555.26 and Within 10% to 73.682% on that historical validation set. |
| Residual correction | Fit Gradient Boosting on actual price minus the base blend's out-of-fold prediction, then added the predicted residual in pounds. An early correction to the standalone text tree increased MAE from £2,092.77 to £2,118.72. For the later depth-30 Lasso/tree blend, the correction improved test MAE from £1,438.26 to £1,415.90 and Within 10% from 74.899% to 75.508%. |
| Ridge residual correction | On the 73,695-row grouped validation set, Huber Gradient Boosting reduced saved Ridge MAE from £1,764.78 to £1,735.31 and increased Within 10% from 71.864% to 72.758%. AdaBoost on the same base reached £2,009.68 and 70.659%, so the Huber correction was retained for that workflow. |

The basic linear model is saved as `linear_reg.joblib`. The historical 70/30 Extra Trees/Ridge blend is saved as `used_car_ensemble.joblib`. The Streamlit app uses the separate three-model bundle described below.

## Model used by the app

The artifact contains Decision Tree + log-price Lasso, Random Forest + log-price Lasso, and Extra Trees + log-price Ridge. Each component adds its own Gradient Boosting correction in pounds. The displayed price is their arithmetic mean. The voted band comes from averaging per-model scores for **under £10,000**, **£10,000 to under £25,000**, and **£25,000 or more**. The band scores use an assumed log-price spread of 0.10 and have no reported calibration study.

| Original 88,120-listing test benchmark | MAE (£) | RMSE (£) | MAPE (%) | Within 10% (%) | Band accuracy (%) |
|---|---:|---:|---:|---:|---:|
| Decision Tree + Lasso + Gradient Boosting | 1,415.90 | 10,903.12 | 9.193 | 75.508 | 94.841 |
| Random Forest + Lasso + Gradient Boosting | 1,447.46 | 10,667.60 | 9.346 | 75.010 | 94.745 |
| Extra Trees + Ridge + Gradient Boosting | 1,475.95 | 11,014.77 | 9.515 | 75.070 | 94.733 |
| Hard band vote with median price | 1,421.23 | 10,719.15 | 9.210 | 75.487 | 94.824 |
| **Soft band vote with mean price** | **1,414.11** | 10,690.61 | 9.222 | **75.587** | **94.857** |

Averaging reduced MAE by **£1.78** and put **69 more listings** within 10% compared with the original Decision Tree component. The mean price chosen by the app is independent of the band rule. Assigning that mean to a band directly scored 94.850% band accuracy, while soft voting scored 94.857%.

## Follow-up experiments and decisions

The work below tested whether model refinements would justify changing the shipped bundle. Small gains are reported as observed differences. No statistical significance test was run.

| Follow-up test | Observation | Why it stayed outside the app bundle |
|---|---|---|
| Coarse-to-fine Decision Tree | On the original clean split, moving from depth 30 to 33 with leaf size 5 improved standalone MAE by £6.55. The rebuilt Lasso/boosting blend reached £1,414.64 MAE and 75.555% within 10%, gaining 41 close predictions over the depth-30 component. | The component gain was small. Voting with the updated model was unevaluated. |
| Coarse-to-fine Random Forest | Moving from 12 to 36 trees, depth 24 to 32, and 20,000 to 50,000 draws per tree reduced standalone MAE from £2,406.35 to £1,994.32. Its corrected blend reached £1,427.42 MAE, £10,576.60 RMSE and 75.394% within 10%. | A substantial standalone gain became a smaller blend gain. The rebuilt component improved RMSE but trailed the shipped mean on MAE and Within 10%. |
| Ridge/Lasso substitutions and LinearSVR | The corrected Decision Tree/Ridge blend reached £1,433.48 MAE and 75.398% within 10%. Random Forest/Ridge reached £1,474.36 and 74.876%. Extra Trees/Lasso reached £1,459.58 and 74.981%, improving MAE over Extra Trees/Ridge while losing 0.090 percentage points within 10%. LinearSVR/Lasso reached £1,479.61 MAE, £10,175.22 RMSE and 74.114% within 10%. LinearSVR/Ridge reached £1,529.99 and 73.942%. | The Extra Trees substitution produced a mixed result. LinearSVR/Lasso reduced RMSE, increased MAE and lost percentage accuracy. |
| PCA on numeric inputs | Retained 21 of 28 components explaining 96.10% of numeric variance. The depth-30 blend's MAE increased from £1,415.90 to £1,685.98 and Within 10% fell from 75.508% to 69.453%. | Both primary price metrics worsened. |
| CountVectorizer in the depth-33 blend | Word and word-pair counts helped the standalone tree's MAE (£2,048.12 to £2,022.27), but worsened Lasso. Final blend MAE was £1,569.64 and Within 10% was 71.922%. | The isolated tree improvement did not carry over to the combined model. Existing model settings were reused for this encoding trial. |
| MiniBatchKMeans distances | Tested 5, 10 and 20 clusters using age, log mileage, horsepower and engine size. The ten-cluster model reached £1,403.84 MAE, 9.009% MAPE and 75.588% within 10%. | The MAE gain was modest, test RMSE rose versus the depth-33 reference, and coverage was effectively level with the shipped average. |
| Closest 20% per K-means cluster | Reclustered 70,496 listings. RMS distance on the retained points fell from 0.411 to 0.389 in the original standardized space. Applying those centres to all training listings increased RMS distance from 0.934 to 0.941. | The tighter profiles describe selected central listings. Regression with the new centres was unevaluated. |
| DBSCAN features | Tested six `eps`/minimum-point settings with a 20,000-row clustering sample per fold. The selected setting (`eps=0.12`, `min_samples=10`) reached 75.631% within 10%, £1,422.48 MAE and £10,987.90 RMSE. It assigned about 53% of test listings to noise status. | It added 38 predictions within 10% over K-means and raised MAE by £18.65. The gain on coverage was small and came with higher pound error. |
| Upweighting residuals above 15% | Identified 52,130 training examples using out-of-fold base-blend errors. Weighting them 2× reached 85.700% within 15% versus 85.653% for ordinary DBSCAN correction, but Within 10% fell to 75.468%. At 3×, it fell to 75.340%. A correction trained solely on difficult rows reached 61.692% within 10% overall. | The small gains on selected metrics or difficult listings came at the cost of the primary Within 10% metric. |
| Corrected cleaner and Elastic Net | With the corrected cohort, tuned Elastic Net (`alpha=0.00003`, `l1_ratio=0.5`), depth-33 tree and boosting reached £1,414.75 MAE and £10,731.58 RMSE. The comparable Lasso run reached £1,417.37 and £10,888.12. Within 10% fell from 75.537% to 75.479%, a difference of 51 listings. | Elastic Net improved pound-error metrics while slightly reducing percentage accuracy. The trade-off did not establish a clear upgrade. |

The error review exported predictions outside 10% for inspection. The K-means blend missed that margin on **21,512 test listings** and **60,954 fitted training listings**. Among the test cases, failure rates were **59.61%** below £5,000, **77.32%** for cars at least 20 years old and **66.67%** for make/model combinations with only 1–9 training examples. These groups overlap. The rates describe where the model struggled, while the largest pound errors included expensive listings. A £500 error also represents a larger percentage of a £3,000 car than a £30,000 car.

## CatBoost, XGBoost and LightGBM experiments

The next experiments used `train_clean.csv` and `test_clean.csv`. Base estimators learned `log1p(price_gbp)`. Their predictions were converted to pounds before blending. Gradient Boosting learned the residual `actual price - base blend price` on 70,492 grouped held-out training predictions. The later correction and voting searches used three grouped folds on those rows.

The first CatBoost voting trial used Decision Tree/Lasso, Random Forest/Lasso, and Extra Trees/Lasso blends with CatBoost and Huber corrections. Equal hard voting reached **76.244% within 10%** and **£1,424.16 MAE**. Equal soft voting reached **76.293%** and **£1,423.36**. The Decision Tree member had the lowest MAE in that comparison at **£1,410.95**. In a separate Extra Trees comparison, switching from Lasso to Ridge moved Within 10% from **75.855% to 75.860%** and MAE from **£1,454.06 to £1,456.90**.

To compare boosters directly, the Decision Tree and log-price Lasso weights were fixed at 10% and 65%, with 25% assigned to the booster. The Gradient Boosting correction used absolute-error loss.

| Booster in the same Decision Tree/Lasso blend | MAE | RMSE | MAPE | Within 10% |
|---|---:|---:|---:|---:|
| CatBoost | £1,412.21 | £11,306.19 | 8.847% | 76.357% |
| LightGBM | £1,345.71 | £11,541.28 | 8.550% | 77.680% |
| **XGBoost** | **£1,335.02** | **£11,203.12** | **8.516%** | **77.820%** |

Subsequent trials moved to **7.5% tree model, 37.5% log-price Lasso, and 55% XGBoost** for each blend. The selected XGBoost learned log price with native categorical inputs, 650 boosting rounds, depth 10, and a 0.08 learning rate. The Decision Tree blend with the original 40-tree correction reached **78.862% within 10%**, **£1,326.53 MAE**, and **£13,466.82 RMSE**. The new ratio improved percentage accuracy and MAE, with higher RMSE than the 10/65/25 ratio.

### Feature experiments, price ranges and deal ranking

- Out-of-fold target and frequency encodings reached **71.028%** and **71.990% within 10%**, respectively, versus **74.056%** for one-hot LightGBM in the same feature experiment. Seller and postcode features reached **73.959%**, and adding listing age reached **74.124%**. Comparable-car features and parsed trim/specification features reached **74.150%** and **74.767%**. The combined features reached **75.019%**, increasing to **75.735%** after a full-training refit. Price and age specialists lowered MAE within the feature experiment and reached **74.459%**.
- The quantile correction for the CatBoost blend produced a 10th–90th percentile range that covered **81.815%** of test asking prices, with a median width of **£2,624.19** and **63.763%** coverage for cars listed at £50,000 or more. Median quantile regression and the absolute-error correction produced the same point-prediction scores. In the separate LightGBM feature experiment, calibrating intervals by price and age gave **89.681%** coverage with a **£4,021.48** median width, versus **89.983%** and **£5,446.45** for a global interval.
- For the independent comparable-car benchmark, a qualifying deal was a listing at least 10% below its peer-price reference. Training comparables found **980 qualifying deals among the top 1,000**, versus **793** for discounts from the corrected Decision Tree/Lasso/CatBoost blend. These counts describe agreement with the peer benchmark. The underlying prices are advertised listings.

## Tuned corrections and Extra Trees refit

For each of the three XGBoost blends, 17 Gradient Boosting configurations were compared by grouped validation Within 10%. The selected correction used **65 trees, depth 4, learning rate 0.05, 30 samples per leaf, and absolute-error loss**. With the earlier tree components, the tuned corrections added **64 test hits** for Decision Tree, **86** for Random Forest, and **33** for Extra Trees over their original 40-tree corrections.

| Decision Tree blend correction | MAE | RMSE | MAPE | Within 10% |
|---|---:|---:|---:|---:|
| **Tuned absolute error** | £1,324.10 | £13,465.87 | **8.037%** | **78.934%** |
| Tuned Huber with `alpha=0.75` | **£1,323.56** | £13,459.99 | 8.068% | 78.921% |
| Squared error selected by grouped validation Within 10% | £1,406.79 | **£13,102.35** | 8.656% | 78.451% |
| Squared error selected by grouped validation RMSE | £1,435.24 | £13,324.38 | 8.938% | 78.174% |

Huber had a £0.54 MAE advantage over the tuned absolute-error correction. The absolute-error version put 12 more listings within 10% than Huber and 426 more than the squared-error version with the lowest observed test RMSE. Absolute error was used in the saved blends because Within 10% was the primary selection metric.

The completed coarse-to-fine Extra Trees search moved from **12 trees and 40,000 bootstrap draws per tree** to **24 trees and 50,000 draws**. The winner used `max_depth=32`, `min_samples_leaf=2`, and `max_features=0.70`. Standalone test MAE fell from **£2,143.85 to £1,989.06**, and Within 10% rose from **63.614% to 66.508%**. In the corrected XGBoost/Lasso blend, replacing the earlier Extra Trees component moved test MAE from **£1,337.83 to £1,334.43** and Within 10% from **78.823% to 78.891%**, a gain of **60 listings**. Grouped validation Within 10% moved from **78.403% to 78.392%**.

## Latest calibrated voting results

On grouped validation for the Decision Tree blend, a global multiplier of **×0.999** added two Within 10% hits. On the test set it added **27 hits**. Using three multipliers based on the original predicted price bands gave **78.905% within 10%** on test, compared with **78.965%** for the single multiplier. The same **×0.999** multiplier was then applied to the Random Forest and updated Extra Trees blends, adding **7** and **19** test hits, respectively. Each saved member applies the multiplier once, after adding its Gradient Boosting correction.

The final weights below are across the three complete blends in **Decision Tree / Random Forest / Extra Trees** order. Hard voting uses the median or weighted median of the three asking-price estimates. Soft voting uses their mean or weighted mean. For the price band, soft voting combines scores calculated separately from each member's price prediction.

| Calibrated model or vote | Weights | MAE | RMSE | Within 10% | Listings within 10% |
|---|---|---:|---:|---:|---:|
| Decision Tree blend | — | **£1,324.25** | **£13,474.05** | 78.965% | 69,584 |
| Random Forest blend | — | £1,335.09 | £13,675.61 | 78.923% | 69,547 |
| Extra Trees blend | — | £1,334.74 | £13,697.04 | 78.913% | 69,538 |
| Equal hard | Equal | £1,331.91 | £13,674.26 | 78.973% | 69,591 |
| Equal soft | Equal | £1,328.53 | £13,610.69 | 78.957% | 69,577 |
| Weighted hard selected on validation | 50 / 25 / 25 | £1,326.15 | £13,570.01 | 78.958% | 69,578 |
| Weighted soft selected on validation | 50 / 5 / 45 | £1,326.46 | £13,578.76 | 78.953% | 69,573 |
| **Weighted soft saved from the test comparison** | **60 / 25 / 15** | £1,325.98 | £13,552.95 | **78.976%** | **69,594** |

The weight search compared 171 ratios on 70,492 grouped validation listings. Among the ratios checked on the repeatedly used test set, the saved **60 / 25 / 15** vote led on Within 10% by **three listings** over equal hard voting. It also recorded **8.024% MAPE**, **0.823 R²**, and **95.407% price-band accuracy**. The separately tested confidence-based selector reached **78.871% within 10%** on the earlier uncalibrated trio. Its confidence scores were more useful for flagging prediction reliability than for choosing a blend.

### Run the saved XGBoost ensemble

The latest cells of [ensembling.ipynb](ensembling.ipynb) load the three calibrated members, score `test_clean.csv`, and write [weighted_soft_vote_ensemble.joblib](weighted_soft_vote_ensemble.joblib). The export stores the fitted member bundles and the voting weights. Its XGBoost models are stored in separate files.

| Member bundle | Matching XGBoost file |
|---|---|
| `final_decisiontree.joblib` | `final_decisiontree_xgboost.ubj` |
| `final_randomforest.joblib` | `final_randomforest_xgboost.ubj` |
| `final_extratrees.joblib` | `final_extratrees_xgboost.ubj` |

1. Use an environment matching the saved models' **scikit-learn 1.5.2** and **XGBoost 3.1.3** versions. The app's requirements describe the separate Streamlit bundle.
2. Keep the `.joblib` bundles and matching `.ubj` files together. The `.ubj` files are available in the local training folder. Set `MODEL_DIR`, `HELPER_DIR` for `predict_tuned_xgb_ensemble.py`, and the CSV path in the notebook to their local locations.
3. Run the latest evaluation cell. Use the per-member predictions when reproducing the recorded weighted price-band score. If you move the saved ensemble artifact, update the saved `xgb_dir` for each member or recreate the artifact from the relocated files.

## Reading the results

- **MAE** is average absolute error in pounds. **RMSE** gives larger errors more weight. **MAPE** averages absolute percentage errors.
- **Within 10%** in the notebook benchmark uses the actual price as its denominator. The app's asking-price comparison uses the estimated price, so its batch indicator can differ.
- **Band accuracy** measures whether the listing was placed in the correct broad price range. A prediction can fall in the correct band while missing the actual price by more than 10%.
- The same holdout was inspected repeatedly. These comparisons describe the recorded experiments on that cohort. A fresh holdout would be needed for an independent estimate of the selected model's generalisation.

## Repository guide

| File | Purpose |
|---|---|
| [app.py](app.py), [car_logic.py](car_logic.py) | Streamlit interface, feature construction, prediction and asking-price comparison. |
| [build_reference_data.py](build_reference_data.py), [reference_data.json](reference_data.json) | Reference specifications and sampled market listings. |
| [data_cleaning.ipynb](data_cleaning.ipynb), [cleaning notes](README_data_cleaning.md) | Raw-data split and staged cleaning. |
| [EDA and More Cleaning.ipynb](EDA%20and%20More%20Cleaning.ipynb), [EDA notes](README_EDA_%26_Cleaning.md) | Exploration, anomaly review and the v08 export. |
| [linear_regression.ipynb](linear_regression.ipynb), [linear model notes](README_linear_regression.md) | Linear models, regularization, target transforms and feature experiments. |
| [decision_tree.ipynb](decision_tree.ipynb), [Decision Tree notes](README_decision_tree.md) | Tree tuning, grouped validation and linear/tree blends. |
| [random_forest.ipynb](random_forest.ipynb), [Random Forest notes](README_Random_forest.md) | Forest, bagging, pasting, Extra Trees and boosting experiments. |
| [ensembling.ipynb](ensembling.ipynb) | Weighted averaging, stacking, voting, the Streamlit bundle and the calibrated XGBoost export. |
| [tests/test_car_logic.py](tests/test_car_logic.py) | Prediction and preprocessing checks. Run with `python -m pytest tests -q` in an environment with pytest installed. |

Notebook experiments use several saved snapshots. Run the relevant notebook in order, and replace any machine-specific paths with the corresponding local data or artifact paths. The follow-up results in this README come from separate local runs and are included here to document the experiments and selection decisions.
