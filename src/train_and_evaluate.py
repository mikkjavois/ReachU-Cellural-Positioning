"""
Usage:
    python train_and_evaluate.py
    python train_and_evaluate.py --csv path/to/data-original.csv
"""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Allow importing detect_anomalies whether run from project root or src/
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "src" else SCRIPT_DIR
for candidate_dir in (SCRIPT_DIR, PROJECT_ROOT / "src"):
    if candidate_dir.exists() and str(candidate_dir) not in sys.path:
        sys.path.insert(0, str(candidate_dir))

from .detect_anomalies import detect_trajectory_anomalies  # noqa: E402


CAT_COLS = [
    "network",
    "geometry_type",
    "cell_updated_flag",
    "device_interface_type",
    "server",
    "application_name",
    "message_name",
    "apn_name",
]
NUM_COLS = ["rat_id", "outer_radius", "inner_radius"]
FEATURE_COLS = CAT_COLS + NUM_COLS
TARGET_COL = "is_anomaly"


def resolve_default_csv() -> Path:
    """Finds data-original.csv in either data/raw/ or the project root."""
    candidates = [
        PROJECT_ROOT / "data" / "raw" / "data-original.csv",
        PROJECT_ROOT / "data-original.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def load_and_prepare_data(csv_path: Path) -> pd.DataFrame:
    """Loads raw signaling data, generates anomaly labels, and prepares stateless features."""
    raw_df = pd.read_csv(csv_path)
    df = detect_trajectory_anomalies(raw_df)

    prep_df = df.sort_values("step").reset_index(drop=True).copy()
    for col in CAT_COLS:
        prep_df[col] = prep_df[col].astype("object").fillna("MISSING").astype(str)

    return prep_df


def evaluate_predictions(name: str, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Computes classification, ranking, and operational retention metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Method": name,
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 3),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 3),
        "F1": round(float(f1_score(y_true, y_pred, zero_division=0)), 3),
        "PR-AUC": round(float(average_precision_score(y_true, y_prob)), 3),
        "ROC-AUC": round(float(roc_auc_score(y_true, y_prob)), 3),
        "Good Kept (%)": round(float(tn / (tn + fp) * 100), 2),
        "Anomalies Caught": f"{tp}/{tp + fn}",
    }


def save_comparison_plot(eval_df: pd.DataFrame, output_path: Path) -> None:
    """Generates and saves the two-panel benchmark & operational trade-off figure."""
    plot_spec = [
        ("Baseline 1: Majority Class (Keep All)", "Majority Class\n(Keep All)", "#7F7F7F", (-8, 5, "right")),
        ("Baseline 2: Simple Rule (apn='pda' | NGAPPATH_SWITCH)", "Simple Rule\n(apn/NGAP)", "#E45756", (6, 4, "left")),
        ("Logistic Regression (balanced)", "Logistic\nRegression", "#B279A2", (6, 4, "left")),
        ("Decision Tree (depth=4, balanced)", "Decision Tree\n(depth=4)", "#72B7B2", (6, 2, "left")),
        ("HistGradientBoosting (thr=0.20)", "HistGradient\nBoosting (0.20)", "#54A24B", (6, 4, "left")),
        ("Random Forest (balanced, thr=0.50)", "Random Forest\n(thr=0.50)", "#4C78A8", (-8, -3, "right")),
        ("Random Forest (balanced, thr=0.60)", "Random Forest\n(thr=0.60)", "#1F4E78", (-8, 4, "right")),
    ]

    indexed = eval_df.set_index("Method")
    labels = [item[1] for item in plot_spec]
    pr_auc_vals = [indexed.loc[item[0], "PR-AUC"] for item in plot_spec]
    f1_vals = [indexed.loc[item[0], "F1"] for item in plot_spec]
    recall_pct = [indexed.loc[item[0], "Recall"] * 100 for item in plot_spec]
    kept_pct = [indexed.loc[item[0], "Good Kept (%)"] for item in plot_spec]
    colors = [item[2] for item in plot_spec]
    offsets = [item[3] for item in plot_spec]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)

    x = np.arange(len(labels))
    width = 0.36
    rects1 = axes[0].bar(x - width / 2, pr_auc_vals, width, label="PR-AUC (Ranking)", color="#4C78A8")
    rects2 = axes[0].bar(x + width / 2, f1_vals, width, label="F1-Score (Operating Point)", color="#F58518")
    axes[0].axhline(pr_auc_vals[0], color="#666666", linestyle="--", linewidth=1, label="No-Skill PR-AUC")
    axes[0].set_ylabel("Score")
    axes[0].set_title("Test Set Ranking & F1 Comparison")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 0.58)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="upper left")

    for rect in rects1:
        h = rect.get_height()
        axes[0].annotate(f"{h:.2f}", (rect.get_x() + rect.get_width() / 2, h), ha="center", va="bottom", fontsize=7.5)
    for rect in rects2:
        h = rect.get_height()
        axes[0].annotate(f"{h:.2f}", (rect.get_x() + rect.get_width() / 2, h), ha="center", va="bottom", fontsize=7.5)

    for i, label in enumerate(labels):
        clean_lbl = label.replace("\n", " ")
        axes[1].scatter(kept_pct[i], recall_pct[i], s=110, color=colors[i], zorder=4)
        ox, oy, ha = offsets[i]
        axes[1].annotate(
            clean_lbl,
            (kept_pct[i], recall_pct[i]),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha,
            fontsize=8,
            fontweight="bold" if "Random Forest" in clean_lbl else "normal",
        )

    axes[1].set_xlabel("Good Records Retained (%)")
    axes[1].set_ylabel("Trajectory Anomalies Caught / Recall (%)")
    axes[1].set_title("Operational Trade-Off: Data Retention vs. Anomaly Recall")
    axes[1].set_xlim(60, 102)
    axes[1].set_ylim(-5, 78)
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate stateless trajectory anomaly classifiers.")
    parser.add_argument("--csv", type=Path, default=resolve_default_csv(), help="Path to raw signaling CSV.")
    parser.add_argument("--train-frac", type=float, default=0.75, help="Chronological train split fraction.")
    parser.add_argument(
        "--fig-out",
        type=Path,
        default=PROJECT_ROOT / "figures" / "model_comparison.png",
        help="Output path for the benchmark comparison figure.",
    )
    args = parser.parse_args()

    prep_df = load_and_prepare_data(args.csv)
    split_idx = int(len(prep_df) * args.train_frac)
    train_df = prep_df.iloc[:split_idx].copy()
    test_df = prep_df.iloc[split_idx:].copy()

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET_COL].values
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET_COL].values

    print(f"Loaded {len(prep_df)} rows from {args.csv.name}")
    print(f"Train split: {len(train_df)} rows | Anomalies: {y_train.sum()} ({y_train.mean() * 100:.2f}%)")
    print(f"Test  split: {len(test_df)} rows | Anomalies: {y_test.sum()} ({y_test.mean() * 100:.2f}%)\n")

    preprocessor = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )

    candidates = {
        "Decision Tree (depth=4, balanced)": DecisionTreeClassifier(
            max_depth=4, class_weight="balanced", random_state=42
        ),
        "Logistic Regression (balanced)": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Random Forest (balanced, thr=0.50)": RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
        ),
        "HistGradientBoosting (thr=0.50)": HistGradientBoostingClassifier(
            max_depth=5, random_state=42
        ),
    }

    # Chronological 4-fold Cross-Validation on Training Split
    tscv = TimeSeriesSplit(n_splits=4)
    cv_rows = []
    for name, clf in candidates.items():
        pipe = Pipeline([("pre", preprocessor), ("clf", clf)])
        cv_rows.append(
            {
                "Model": name,
                "CV F1": round(float(cross_val_score(pipe, X_train, y_train, cv=tscv, scoring="f1").mean()), 3),
                "CV PR-AUC": round(
                    float(cross_val_score(pipe, X_train, y_train, cv=tscv, scoring="average_precision").mean()), 3
                ),
                "CV ROC-AUC": round(float(cross_val_score(pipe, X_train, y_train, cv=tscv, scoring="roc_auc").mean()), 3),
            }
        )
    print("=== 4-Fold TimeSeriesSplit Cross-Validation (Train Split) ===")
    print(pd.DataFrame(cv_rows).to_string(index=False))
    print()

    # Fit on Full Train Split and Evaluate on Unseen Test Split
    fitted_models = {}
    for name, clf in candidates.items():
        pipe = Pipeline([("pre", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    dummy_prob = dummy.predict_proba(X_test)[:, 1]
    rule_pred = ((X_test["apn_name"] == "pda") | (X_test["message_name"] == "NGAPPATH_SWITCH")).astype(int).values

    rf_probs = fitted_models["Random Forest (balanced, thr=0.50)"].predict_proba(X_test)[:, 1]
    hgb_probs = fitted_models["HistGradientBoosting (thr=0.50)"].predict_proba(X_test)[:, 1]

    eval_rows = [
        evaluate_predictions("Baseline 1: Majority Class (Keep All)", y_test, dummy_pred, dummy_prob),
        evaluate_predictions("Baseline 2: Simple Rule (apn='pda' | NGAPPATH_SWITCH)", y_test, rule_pred, rule_pred.astype(float)),
    ]
    for name, pipe in fitted_models.items():
        eval_rows.append(evaluate_predictions(name, y_test, pipe.predict(X_test), pipe.predict_proba(X_test)[:, 1]))

    eval_rows.append(
        evaluate_predictions("Random Forest (balanced, thr=0.60)", y_test, (rf_probs >= 0.60).astype(int), rf_probs)
    )
    eval_rows.append(
        evaluate_predictions("HistGradientBoosting (thr=0.20)", y_test, (hgb_probs >= 0.20).astype(int), hgb_probs)
    )

    eval_df = pd.DataFrame(eval_rows)
    print("--- Unseen Chronological Test Split Evaluation ---")
    print(eval_df.to_string(index=False))
    print()

    # 3. Breakdown by Anomaly Subtype
    test_eval = test_df.copy()
    test_eval["rf_050"] = (rf_probs >= 0.50).astype(int)
    test_eval["rf_060"] = (rf_probs >= 0.60).astype(int)
    test_eval["hgb_020"] = (hgb_probs >= 0.20).astype(int)

    reason_rows = []
    for reason, grp in test_eval[test_eval["is_anomaly"]].groupby("anomaly_reason"):
        reason_rows.append(
            {
                "Anomaly Type": reason,
                "Test Count": len(grp),
                "RF (thr=0.50) Caught": f"{grp['rf_050'].sum()} ({grp['rf_050'].mean() * 100:.1f}%)",
                "RF (thr=0.60) Caught": f"{grp['rf_060'].sum()} ({grp['rf_060'].mean() * 100:.1f}%)",
                "HGB (thr=0.20) Caught": f"{grp['hgb_020'].sum()} ({grp['hgb_020'].mean() * 100:.1f}%)",
            }
        )
    print("--- Recall Breakdown by Anomaly Subtype ---")
    print(pd.DataFrame(reason_rows).to_string(index=False))

    save_comparison_plot(eval_df, args.fig_out)
    print(f"\nSaved benchmark comparison chart to {args.fig_out}")


if __name__ == "__main__":
    main()