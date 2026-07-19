# Customer Churn Classification

Trains and compares four classification approaches for predicting customer
churn (`Exited`), from an interpretable baseline up to a recall-tuned
ensemble.

## Data

`Customer Churn new.csv` — 10,000 customers, one row each. Columns:

| Column | Used as |
|---|---|
| RowNumber, CustomerId, Surname | dropped (identifiers only) |
| CreditScore, Age, Tenure, Balance, EstimatedSalary | numeric features |
| Geography, Gender | categorical features |
| Exited | target (1 = churned, 0 = stayed) |

The target is imbalanced (~20% churn), so every model applies class
weighting and/or threshold tuning rather than training on raw class counts.

## Setup

```bash
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn
```

Tested with Python 3.14, scikit-learn 1.9, xgboost 3.3, lightgbm 4.7.

## Usage

Run from a directory containing `Customer Churn new.csv`:

```bash
python churn_models.py
```

This prints metrics to the console and writes results to `./outputs/`.

## Models

1. **Random Forest** — class-weighted baseline; also produces feature
   importances.
2. **Gradient Boosting** — XGBoost and LightGBM, both class-weighted for
   the 80/20 imbalance.
3. **Stacked ensemble** — Logistic Regression + Random Forest + XGBoost,
   meta-learned by a Logistic Regression on top.
4. **Recall-tuned voting ensemble** — soft-voting SVM + Random Forest +
   XGBoost, with the decision threshold swept to maximize churn recall
   subject to a precision floor of 0.35.

All models share a `ColumnTransformer` preprocessing step: numeric
features are standardized, categorical features are one-hot encoded.
Train/test split is 80/20, stratified on the target, with a fixed random
seed (42) for reproducibility.

## Outputs (`./outputs/`)

- **`model_comparison.csv`** — ROC-AUC, PR-AUC, recall, and F1 for each
  model, side by side.
- **`confusion_matrices.png`** — confusion matrix per model.
- **`roc_curves.png`** — overlaid ROC curves for all four models.
- **`feature_importances.png`** — Random Forest feature importance bar
  chart.

### Latest run results

| Model | ROC-AUC | PR-AUC | Recall (churn) | F1 (churn) |
|---|---|---|---|---|
| 1. Random Forest (baseline) | 0.786 | 0.514 | 0.693 | 0.519 |
| 2a. XGBoost (class-weighted) | 0.782 | 0.514 | 0.661 | 0.516 |
| 2b. LightGBM (class-weighted) | 0.786 | 0.518 | 0.686 | 0.529 |
| 3. Stacked ensemble | 0.788 | 0.517 | 0.346 | 0.450 |
| 4. Recall-tuned voting ensemble | 0.787 | 0.517 | **0.803** | 0.488 |

All models land around the same ROC-AUC (~0.78-0.79) — the differences
show up in the recall/precision trade-off instead. The stacked ensemble
optimizes overall accuracy and under-flags churners (lowest recall); the
recall-tuned voting ensemble deliberately trades precision for catching
80% of churners, which is usually the more useful trade-off for a
retention use case where missing a churner is costlier than a false
alarm.
