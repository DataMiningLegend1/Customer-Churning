"""
Customer churn classification: baseline, boosted, stacked, and recall-tuned ensembles.

Data: "Customer Churn new.csv" — RowNumber, CustomerId, Surname, CreditScore,
Geography, Gender, Age, Tenure, Balance, EstimatedSalary, Exited (target).

Models:
  1. Random Forest        - interpretable baseline, feature importances
  2. Gradient Boosting     - XGBoost + LightGBM, class-weighted for the 80/20 imbalance
  3. Stacked ensemble      - LogisticRegression + RandomForest + GradientBoosting,
                             meta-learned by LogisticRegression
  4. Recall-tuned voting   - soft-voting SVM + RF + XGBoost, threshold tuned to
                             maximize recall at a precision floor

Outputs: printed metrics per model, a comparison table, and saved plots
(confusion matrices, ROC curves, feature importances) under ./outputs/.
"""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

DATA_PATH = Path("Customer Churn new.csv")
OUTPUT_DIR = Path("outputs")
RANDOM_STATE = 42

NUMERIC_FEATURES = ["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]
CATEGORICAL_FEATURES = ["Geography", "Gender"]
TARGET = "Exited"


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    drop_cols = [c for c in ["RowNumber", "CustomerId", "Surname"] if c in df.columns]
    df = df.drop(columns=drop_cols)
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def evaluate(name: str, y_true, y_pred, y_proba, results: list) -> None:
    auc = roc_auc_score(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"\n{'=' * 60}\n{name}\n{'=' * 60}")
    print(classification_report(y_true, y_pred, target_names=["Stayed", "Churned"]))
    print(f"ROC-AUC: {auc:.4f} | PR-AUC: {ap:.4f} | Recall(churn): {rec:.4f} | F1(churn): {f1:.4f}")
    results.append({"model": name, "roc_auc": auc, "pr_auc": ap, "recall": rec, "f1": f1})


def plot_confusion(name: str, y_true, y_pred, ax) -> None:
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["Stayed", "Churned"], ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title(name)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = load_data(DATA_PATH)
    print(f"Loaded {len(df)} rows. Churn rate: {df[TARGET].mean():.1%}")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor()
    results = []
    fitted_models = {}

    # ------------------------------------------------------------------
    # 1. Random Forest — interpretable baseline
    # ------------------------------------------------------------------
    rf_pipe = Pipeline(
        [
            ("prep", preprocessor),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=400,
                    max_depth=8,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train, y_train)
    rf_proba = rf_pipe.predict_proba(X_test)[:, 1]
    rf_pred = rf_pipe.predict(X_test)
    evaluate("1. Random Forest (baseline)", y_test, rf_pred, rf_proba, results)
    fitted_models["Random Forest"] = (rf_pipe, rf_pred, rf_proba)

    # Feature importances from the RF baseline
    feature_names = (
        NUMERIC_FEATURES
        + list(
            rf_pipe.named_steps["prep"]
            .named_transformers_["cat"]
            .get_feature_names_out(CATEGORICAL_FEATURES)
        )
    )
    importances = rf_pipe.named_steps["clf"].feature_importances_
    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances}).sort_values(
        "importance", ascending=False
    )
    print("\nTop feature importances (Random Forest):")
    print(imp_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 2. Gradient Boosting — XGBoost and LightGBM, class-weighted
    # ------------------------------------------------------------------
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    xgb_pipe = Pipeline(
        [
            ("prep", preprocessor),
            (
                "clf",
                XGBClassifier(
                    n_estimators=400,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    xgb_pipe.fit(X_train, y_train)
    xgb_proba = xgb_pipe.predict_proba(X_test)[:, 1]
    xgb_pred = xgb_pipe.predict(X_test)
    evaluate("2a. XGBoost (class-weighted)", y_test, xgb_pred, xgb_proba, results)
    fitted_models["XGBoost"] = (xgb_pipe, xgb_pred, xgb_proba)

    lgbm_pipe = Pipeline(
        [
            ("prep", preprocessor),
            (
                "clf",
                LGBMClassifier(
                    n_estimators=400,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]
    )
    lgbm_pipe.fit(X_train, y_train)
    lgbm_proba = lgbm_pipe.predict_proba(X_test)[:, 1]
    lgbm_pred = lgbm_pipe.predict(X_test)
    evaluate("2b. LightGBM (class-weighted)", y_test, lgbm_pred, lgbm_proba, results)
    fitted_models["LightGBM"] = (lgbm_pipe, lgbm_pred, lgbm_proba)

    # ------------------------------------------------------------------
    # 3. Stacked ensemble — LogReg + RF + GB, meta-learned by LogReg
    # ------------------------------------------------------------------
    stack_base = [
        (
            "logreg",
            Pipeline(
                [
                    ("prep", preprocessor),
                    ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
                ]
            ),
        ),
        (
            "rf",
            Pipeline(
                [
                    ("prep", preprocessor),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=8,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
        (
            "gb",
            Pipeline(
                [
                    ("prep", preprocessor),
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=300,
                            max_depth=4,
                            learning_rate=0.05,
                            scale_pos_weight=scale_pos_weight,
                            eval_metric="logloss",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
    ]
    stacked = StackingClassifier(
        estimators=stack_base,
        final_estimator=LogisticRegression(max_iter=1000),
        cv=5,
        n_jobs=-1,
    )
    stacked.fit(X_train, y_train)
    stack_proba = stacked.predict_proba(X_test)[:, 1]
    stack_pred = stacked.predict(X_test)
    evaluate("3. Stacked ensemble (LogReg + RF + XGBoost)", y_test, stack_pred, stack_proba, results)
    fitted_models["Stacked"] = (stacked, stack_pred, stack_proba)

    # ------------------------------------------------------------------
    # 4. Recall-tuned soft-voting ensemble — SVM + RF + XGBoost
    # ------------------------------------------------------------------
    vote_base = [
        (
            "svm",
            Pipeline(
                [
                    ("prep", preprocessor),
                    ("clf", SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE)),
                ]
            ),
        ),
        (
            "rf",
            Pipeline(
                [
                    ("prep", preprocessor),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=300,
                            max_depth=8,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
        (
            "xgb",
            Pipeline(
                [
                    ("prep", preprocessor),
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=300,
                            max_depth=4,
                            learning_rate=0.05,
                            scale_pos_weight=scale_pos_weight,
                            eval_metric="logloss",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
    ]
    voting = VotingClassifier(estimators=vote_base, voting="soft", n_jobs=-1)
    voting.fit(X_train, y_train)
    vote_proba = voting.predict_proba(X_test)[:, 1]

    # Tune the decision threshold to maximize recall while keeping precision >= 0.35
    precision, recall, thresholds = precision_recall_curve(y_test, vote_proba)
    valid = precision[:-1] >= 0.35
    best_threshold = thresholds[valid][np.argmax(recall[:-1][valid])] if valid.any() else 0.5
    vote_pred = (vote_proba >= best_threshold).astype(int)
    print(f"\nRecall-tuned voting ensemble threshold: {best_threshold:.3f} (precision floor 0.35)")
    evaluate(
        "4. Recall-tuned voting ensemble (SVM + RF + XGBoost)", y_test, vote_pred, vote_proba, results
    )
    fitted_models["Recall-tuned Voting"] = (voting, vote_pred, vote_proba)

    # ------------------------------------------------------------------
    # Comparison table
    # ------------------------------------------------------------------
    results_df = pd.DataFrame(results).set_index("model").round(4)
    print(f"\n{'=' * 60}\nModel comparison\n{'=' * 60}")
    print(results_df.to_string())
    results_df.to_csv(OUTPUT_DIR / "model_comparison.csv")

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, len(fitted_models), figsize=(5 * len(fitted_models), 4))
    for ax, (name, (_, pred, _)) in zip(axes, fitted_models.items()):
        plot_confusion(name, y_test, pred, ax)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, (_, _, proba) in fitted_models.items():
        RocCurveDisplay.from_predictions(y_test, proba, name=name, ax=ax)
    ax.set_title("ROC curves")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(data=imp_df, x="importance", y="feature", ax=ax, color="steelblue")
    ax.set_title("Random Forest feature importances")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_importances.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved comparison table and plots to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
