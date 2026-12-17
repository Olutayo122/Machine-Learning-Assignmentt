"""Shared, leakage-safe utilities for the diabetes classification project."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "cleaned_dataset.csv"
OUT = ROOT / "results" / "chatgpt"
PLOTS = OUT / "plots"
METRICS = OUT / "metrics"
MODELS = OUT / "models"
RANDOM_STATE = 42
SPLITS = {"80_20": 0.20, "70_30": 0.30}
CV_FOLDS = 5

def ensure_dirs():
    for p in (PLOTS, METRICS, MODELS):
        p.mkdir(parents=True, exist_ok=True)

def load_xy(target_arg=None):
    if not DATA_FILE.exists():
        raise FileNotFoundError("Run data_cleaning.py first.")
    df = pd.read_csv(DATA_FILE)
    preferred = ["outcome_target", "outcome", "target", "diabetes",
                 "diabetes_binary", "class", "label", "diagnosis"]
    target = target_arg
    if target is None:
        for candidate in preferred:
            match = [c for c in df.columns if c.lower() == candidate]
            if match:
                target = match[0]
                break
    if target is None or target not in df.columns:
        candidates = [c for c in df.columns if df[c].dropna().nunique() == 2]
        if len(candidates) == 1:
            target = candidates[0]
        else:
            raise ValueError(f"Target is ambiguous. Binary columns: {candidates}. "
                             "Pass --target with the exact cleaned column name.")
    y = pd.to_numeric(df[target], errors="raise").astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain exactly labels 0 and 1.")
    X = df.drop(columns=[target]).copy()
    if X.empty:
        raise ValueError("No predictor columns remain.")
    return X, y, target

def make_preprocessor(X):
    numeric = X.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", SimpleImputer(strategy="median"), numeric))
    if categorical:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("categorical", cat_pipe, categorical))
    if not transformers:
        raise ValueError("No usable predictor columns.")
    return ColumnTransformer(transformers=transformers, remainder="drop")

def metrics_dict(y_true, y_pred, y_prob):
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
        f1_score, roc_auc_score, average_precision_score)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob))
    }

def json_dump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


"""Clean the supplied Excel workbook without changing the original file."""
from pathlib import Path
import argparse, json, re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "original_dataset.xlsx"
DEST = ROOT / "data" / "cleaned_dataset.csv"
MISSING = {"", "na", "n/a", "nan", "null", "none", "missing",
           "unknown", "?", "-", "--", "not available", "not recorded"}
POSITIVE = {"1", "1.0", "yes", "true", "positive", "pos", "diabetic",
            "diabetes", "present", "detected"}
NEGATIVE = {"0", "0.0", "no", "false", "negative", "neg",
            "non diabetic", "nondiabetic", "absent", "not detected"}
ZERO_SENTINEL_COLUMNS = {
    "glucose_level_mg_dl", "blood_pressure", "skin_thickness",
    "insulin_mu_u_ml", "bmi"
}

def clean_name(value):
    s = str(value).strip().lower()
    s = re.sub(r"\([^)]*\)", lambda m: "_" + m.group(0)[1:-1] + "_", s)
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s

def parse_number(value, column=None):
    if pd.isna(value):
        return np.nan
    s = str(value).strip().strip('"').strip("'").replace("\u00a0", "").replace(" ", "")
    if s.lower() in MISSING:
        return np.nan
    match = re.search(r"[-+]?(?:\d[\d.,]*|[.,]\d+)(?:[eE][-+]?\d+)?", s)
    if not match:
        return np.nan
    token = match.group(0)
    if "," in token and "." in token:
        if token.rfind(",") > token.rfind("."):
            token = token.replace(".", "").replace(",", ".")
        else:
            token = token.replace(",", "")
    elif "," in token:
        parts = token.split(",")
        if column == "diabetes_pedigree_func":
            token = token.replace(",", ".")
        elif len(parts) == 2 and len(parts[1]) in (1, 2):
            token = token.replace(",", ".")
        else:
            token = token.replace(",", "")
    try:
        result = float(token)
        return result if np.isfinite(result) else np.nan
    except (ValueError, OverflowError):
        return np.nan

def normalise_target(series):
    result = []
    unknown = set()
    for value in series:
        if pd.isna(value) or str(value).strip().lower() in MISSING:
            result.append(np.nan)
            continue
        key = str(value).strip().strip('"').strip("'").lower()
        if key in POSITIVE:
            result.append(1)
        elif key in NEGATIVE:
            result.append(0)
        else:
            unknown.add(key)
            result.append(np.nan)
    if unknown:
        raise ValueError(f"Unrecognised target labels: {sorted(unknown)}")
    if pd.Series(result).isna().any():
        raise ValueError("Target contains missing values after normalisation.")
    return pd.Series(result, index=series.index, dtype="int64")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=None,
                        help="Optional raw target column name.")
    args = parser.parse_args()
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    raw = pd.read_excel(SOURCE, header=None, engine="openpyxl")
    header_idx = None
    for i in range(min(15, len(raw))):
        vals = raw.iloc[i].dropna().astype(str).str.strip().str.lower().tolist()
        if any("outcome" in x or "target" in x for x in vals) and len(vals) >= 5:
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("Could not identify the header row in the workbook.")

    headers = [clean_name(x) for x in raw.iloc[header_idx].tolist()]
    data = raw.iloc[header_idx + 1:].copy()
    data.columns = headers
    data = data.dropna(how="all").reset_index(drop=True)
    data = data.loc[:, [c for c in data.columns if c and c != "nan"]]

    target_matches = [c for c in data.columns if "outcome" in c or "target" in c]
    target = args.target or (target_matches[0] if len(target_matches) == 1 else None)
    if target is None or target not in data.columns:
        raise ValueError(f"Target is ambiguous. Candidate columns: {target_matches}")

    before_shape = data.shape
    before_missing = data.isna().sum().to_dict()
    before_duplicates = int(data.duplicated().sum())

    format_audit = {}
    for col in data.columns:
        if col == target:
            continue
        original = data[col]
        parsed = original.map(lambda value: parse_number(value, col))
        format_audit[col] = {
            "quoted_examples": [str(v) for v in original.dropna()
                                if str(v).strip().startswith(('"', "'"))][:8],
            "unit_examples": [str(v) for v in original.dropna()
                              if re.search(r"[A-Za-z]", str(v)) and parse_number(v, col) == parse_number(v, col)][:8],
            "decimal_comma_examples": [str(v) for v in original.dropna()
                                       if re.search(r"\d,\d", str(v))][:8],
            "unparsed_nonmissing": int((original.notna() & parsed.isna()).sum())
        }
        data[col] = parsed

    raw_target = data[target].copy()
    data[target] = normalise_target(raw_target)

    zero_audit = {}
    for col in data.columns:
        if col == target or not pd.api.types.is_numeric_dtype(data[col]):
            continue
        zero_count = int((data[col] == 0).sum())
        zero_audit[col] = {
            "zero_count_before_decision": zero_count,
            "decision": "retain as valid zero"
        }
        if col in ZERO_SENTINEL_COLUMNS:
            data.loc[data[col] == 0, col] = np.nan
            zero_audit[col]["decision"] = (
                "convert zero to missing: zero is not a plausible measured "
                "value for this clinical quantity"
            )
        elif col == "age":
            data.loc[data[col] <= 0, col] = np.nan
            data.loc[data[col] > 120, col] = np.nan
            zero_audit[col]["decision"] = (
                "age zero or above 120 converted to missing; pregnancies zero "
                "and pedigree-function zero are retained"
            )

    sentinel_audit = {}
    for col in data.columns:
        if col == target:
            continue
        sentinel_mask = data[col].isin([-999, -9999, 9999, 99999, 999999])
        sentinel_audit[col] = int(sentinel_mask.sum())
        data.loc[sentinel_mask, col] = np.nan
        if col != "age":
            data.loc[data[col] < 0, col] = np.nan

    outlier_audit = {}
    for col in data.columns:
        if col == target:
            continue
        vals = data[col].dropna()
        if len(vals) >= 4:
            q1, q3 = vals.quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = (q1 - 1.5 * iqr, q3 + 1.5 * iqr) if iqr else (q1, q3)
            count = int(((vals < lo) | (vals > hi)).sum())
            outlier_audit[col] = {
                "lower_iqr_bound": float(lo),
                "upper_iqr_bound": float(hi),
                "flagged_count": count,
                "action": "retained; statistical outliers are not automatically invalid"
            }

    duplicates_after_normalisation = int(data.duplicated().sum())
    data = data.drop_duplicates().reset_index(drop=True)

    data = data.dropna(subset=[target]).reset_index(drop=True)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(DEST, index=False)

    report = {
        "source": str(SOURCE.name),
        "output": str(DEST.relative_to(ROOT)),
        "header_row_zero_based": int(header_idx),
        "target_column": target,
        "shape_before_cleaning": list(before_shape),
        "shape_after_cleaning": list(data.shape),
        "missing_before": before_missing,
        "missing_after": data.isna().sum().to_dict(),
        "duplicates_before": before_duplicates,
        "duplicates_after_format_normalisation": duplicates_after_normalisation,
        "duplicates_removed": int(duplicates_after_normalisation),
        "format_audit": format_audit,
        "zero_audit": zero_audit,
        "sentinel_counts": sentinel_audit,
        "outlier_audit": outlier_audit,
        "target_distribution": data[target].value_counts().to_dict()
    }
    with open(ROOT / "data" / "cleaning_audit.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print("\nBEFORE CLEANING")
    print("Shape:", before_shape)
    print("Missing values:", before_missing)
    print("Exact duplicates:", before_duplicates)
    print("\nAFTER CLEANING")
    print("Shape:", data.shape)
    print("Dtypes:\n", data.dtypes)
    print("Missing values:\n", data.isna().sum())
    print("Duplicates after canonicalisation:", duplicates_after_normalisation)
    print("Target distribution:\n", data[target].value_counts())
    print("\nSaved:", DEST)
    print("Audit:", ROOT / "data" / "cleaning_audit.json")

if __name__ == "__main__":
    main()


"""Exploratory data analysis and labelled plots for the cleaned dataset."""
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ml_common import DATA_FILE, PLOTS, ensure_dirs, load_xy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=None)
    args = parser.parse_args()
    ensure_dirs()
    X, y, target = load_xy(args.target)
    df = X.copy()
    df[target] = y

    print("Shape:", df.shape)
    print("\nDtypes:\n", df.dtypes)
    print("\nDescriptive statistics:\n", df.describe(include="all").T)
    print("\nMissing values:\n", df.isna().sum())
    print("\nClass counts:\n", y.value_counts())
    print("\nClass proportions:\n", y.value_counts(normalize=True))
    print("\nDuplicate rows:", df.duplicated().sum())

    numeric = X.select_dtypes(include=np.number).columns.tolist()
    if not numeric:
        raise ValueError("No numeric features available for EDA.")
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x=target, hue=target, legend=False)
    plt.title("Diabetes Outcome Class Distribution")
    plt.xlabel("Outcome (0 = negative, 1 = positive)")
    plt.ylabel("Number of observations")
    plt.tight_layout()
    plt.savefig(PLOTS / "eda_01_class_distribution.png", dpi=250)
    plt.close()

    missing = X.isna().sum().sort_values(ascending=False)
    plt.figure(figsize=(9, 5))
    sns.barplot(x=missing.values, y=missing.index, color="steelblue")
    plt.title("Missing Values by Clinical Feature")
    plt.xlabel("Missing observations")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(PLOTS / "eda_02_missing_values.png", dpi=250)
    plt.close()

    ncols = 2
    nrows = int(np.ceil(len(numeric) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4*nrows))
    axes = np.array(axes).reshape(-1)
    for i, col in enumerate(numeric):
        sns.histplot(data=X, x=col, kde=True, color="steelblue", ax=axes[i])
        axes[i].set_title(f"Distribution: {col}")
    for ax in axes[len(numeric):]:
        ax.set_visible(False)
    fig.suptitle("Clinical Feature Distributions", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS / "eda_03_feature_distributions.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4*nrows))
    axes = np.array(axes).reshape(-1)
    for i, col in enumerate(numeric):
        plot_df = df[[target, col]].dropna()
        sns.boxplot(data=plot_df, x=target, y=col, hue=target,
                    legend=False, ax=axes[i])
        axes[i].set_title(f"{col} by Diabetes Outcome")
        axes[i].set_xlabel("Outcome")
    for ax in axes[len(numeric):]:
        ax.set_visible(False)
    fig.suptitle("Clinical Feature Boxplots by Class", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS / "eda_04_boxplots_by_class.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    corr = df[numeric + [target]].corr(method="spearman")
    plt.figure(figsize=(11, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Spearman Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(PLOTS / "eda_05_correlation_heatmap.png", dpi=250)
    plt.close()

    records = []
    for col in numeric:
        s = X[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3-q1
        lo, hi = (q1-1.5*iqr, q3+1.5*iqr) if iqr else (q1, q3)
        count = int(((s < lo) | (s > hi)).sum())
        records.append({"feature": col, "lower_bound": lo, "upper_bound": hi,
                        "outlier_count": count,
                        "outlier_percent": 100*count/len(s) if len(s) else 0})
    outliers = pd.DataFrame(records)
    outliers.to_csv(PLOTS.parent / "eda_outlier_analysis.csv", index=False)
    plt.figure(figsize=(10, 5))
    sns.barplot(data=outliers, x="feature", y="outlier_count", color="darkorange")
    plt.title("IQR Outlier Counts by Feature (Flagged, Not Removed)")
    plt.xlabel("Feature")
    plt.ylabel("Outlier count")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS / "eda_06_outlier_analysis.png", dpi=250)
    plt.close()

    zeros = pd.DataFrame({
        "feature": numeric,
        "zero_count": [(X[c] == 0).sum() for c in numeric],
        "zero_percent": [100*(X[c] == 0).sum()/X[c].notna().sum()
                         if X[c].notna().sum() else 0 for c in numeric]
    })
    zeros.to_csv(PLOTS.parent / "eda_zero_value_analysis.csv", index=False)
    plt.figure(figsize=(10, 5))
    sns.barplot(data=zeros, x="feature", y="zero_count", color="slateblue")
    plt.title("Zero Values by Clinical Feature")
    plt.xlabel("Feature")
    plt.ylabel("Zero count")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(PLOTS / "eda_07_zero_values.png", dpi=250)
    plt.close()

    print("\nEDA plots saved to:", PLOTS)

if __name__ == "__main__":
    main()


"""Random Forest experiments: stratified 80:20 and 70:30."""
import argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.metrics import (confusion_matrix, classification_report, roc_curve,
    precision_recall_curve, roc_auc_score, average_precision_score)
from sklearn.pipeline import Pipeline
from ml_common import (ROOT, PLOTS, METRICS, MODELS, RANDOM_STATE, SPLITS,
    CV_FOLDS, ensure_dirs, load_xy, make_preprocessor, metrics_dict, json_dump)

def make_model(X, estimator):
    return Pipeline([("preprocessor", make_preprocessor(X)), ("model", estimator)])

def save_curves(y, probs, prefix, title):
    plt.figure(figsize=(7,5))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y,p):.3f})")
    plt.plot([0,1],[0,1],"--",label="Chance")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title(title + " - ROC"); plt.legend(); plt.tight_layout()
    plt.savefig(PLOTS / f"{prefix}_roc.png", dpi=250); plt.close()

    plt.figure(figsize=(7,5))
    for name, p in probs.items():
        pr, rc, _ = precision_recall_curve(y, p)
        plt.plot(rc, pr, label=name)
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(title + " - Precision-Recall"); plt.legend(); plt.tight_layout()
    plt.savefig(PLOTS / f"{prefix}_pr.png", dpi=250); plt.close()

def save_importance(pipe, prefix, title):
    names = pipe.named_steps["preprocessor"].get_feature_names_out()
    values = pipe.named_steps["model"].feature_importances_
    frame = pd.DataFrame({"feature": names, "importance": values}).sort_values("importance", ascending=False)
    frame.to_csv(METRICS / f"{prefix}_feature_importance.csv", index=False)
    plt.figure(figsize=(9,6))
    sns.barplot(data=frame.head(20), x="importance", y="feature", color="teal")
    plt.title(title); plt.xlabel("Feature importance"); plt.ylabel("Feature")
    plt.tight_layout(); plt.savefig(PLOTS / f"{prefix}_feature_importance.png", dpi=250); plt.close()

def tree_validation(X_train, y_train, X_val, y_val, split):
    rows = []
    for n in [25, 50, 100, 150, 200, 300, 400, 500]:
        model = make_model(X_train, RandomForestClassifier(
            n_estimators=n, random_state=RANDOM_STATE, n_jobs=1))
        model.fit(X_train, y_train)
        p = model.predict_proba(X_val)[:,1]
        rows.append({"n_trees": n, "roc_auc": roc_auc_score(y_val,p),
                     "pr_auc": average_precision_score(y_val,p)})
    frame = pd.DataFrame(rows)
    frame.to_csv(METRICS / f"rf_tree_validation_{split}.csv", index=False)
    plt.figure(figsize=(8,5))
    plt.plot(frame.n_trees, frame.roc_auc, marker="o", label="ROC-AUC")
    plt.plot(frame.n_trees, frame.pr_auc, marker="s", label="PR-AUC")
    plt.xlabel("Number of trees"); plt.ylabel("Validation score")
    plt.title(f"Random Forest Validation Performance vs Trees ({split})")
    plt.legend(); plt.tight_layout()
    plt.savefig(PLOTS / f"rf_tree_validation_{split}.png", dpi=250); plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default=None)
    args = parser.parse_args()
    ensure_dirs()
    X, y, target = load_xy(args.target)
    all_rows = []

    for split, test_size in SPLITS.items():
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)
        if ytr.value_counts().min() < CV_FOLDS:
            raise ValueError("Minority class has too few training samples for 5-fold CV.")

        Xcore, Xval, ycore, yval = train_test_split(
            Xtr, ytr, test_size=0.20, stratify=ytr, random_state=RANDOM_STATE)
        tree_validation(Xcore, ycore, Xval, yval, split)

        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        scoring = {"accuracy":"accuracy", "precision":"precision", "recall":"recall",
                   "f1":"f1", "roc_auc":"roc_auc", "pr_auc":"average_precision"}

        default = make_model(Xtr, RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=1))
        cv_result = cross_validate(default, Xtr, ytr, cv=cv, scoring=scoring,
                                   n_jobs=1, return_train_score=False)
        cv_summary = {k.replace("test_",""): {"mean":float(np.mean(v)), "std":float(np.std(v))}
                      for k,v in cv_result.items() if k.startswith("test_")}
        json_dump(cv_summary, METRICS / f"rf_cv_{split}.json")

        default.fit(Xtr, ytr)
        params = {
            "model__n_estimators":[100,200,300,400,500],
            "model__max_depth":[None,4,6,8,12,20],
            "model__min_samples_split":[2,5,10],
            "model__min_samples_leaf":[1,2,4,8],
            "model__max_features":["sqrt","log2",None],
            "model__class_weight":[None,"balanced","balanced_subsample"]
        }
        search = RandomizedSearchCV(
            make_model(Xtr, RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
            params, n_iter=2, scoring="average_precision", cv=cv,
            random_state=RANDOM_STATE, n_jobs=1, refit=True, verbose=0)
        search.fit(Xtr, ytr)
        tuned = search.best_estimator_

        model_results, probability_dict = {}, {}
        for name, model in [("default", default), ("tuned", tuned)]:
            pred = model.predict(Xte)
            prob = model.predict_proba(Xte)[:,1]
            scores = metrics_dict(yte, pred, prob)
            model_results[name] = scores
            probability_dict[name] = prob
            print(f"\nRandom Forest {split} {name}:")
            print(json.dumps(scores, indent=2))
            print("\nConfusion matrix:\n", confusion_matrix(yte,pred))
            report = classification_report(yte,pred,zero_division=0,output_dict=True)
            json_dump(report, METRICS / f"rf_classification_report_{name}_{split}.json")
            json_dump({"confusion_matrix":confusion_matrix(yte,pred).tolist()},
                      METRICS / f"rf_confusion_{name}_{split}.json")
            cm = confusion_matrix(yte,pred)
            plt.figure(figsize=(5,4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["Predicted 0","Predicted 1"],
                        yticklabels=["Actual 0","Actual 1"])
            plt.title(f"Random Forest {name.title()} Confusion Matrix ({split})")
            plt.tight_layout()
            plt.savefig(PLOTS / f"rf_confusion_{name}_{split}.png", dpi=250); plt.close()
            dump(model, MODELS / f"random_forest_{name}_{split}.joblib")
            save_importance(model, f"rf_{name}_{split}",
                            f"Random Forest {name.title()} Feature Importance ({split})")
            for metric, value in scores.items():
                all_rows.append({"model":"Random Forest","split":split,
                                 "configuration":name,"metric":metric,"value":value})

        save_curves(yte, probability_dict, f"rf_{split}", f"Random Forest {split}")
        payload = {"model":"Random Forest","target":target,"split":split,
                   "test_size":test_size,"random_state":RANDOM_STATE,
                   "cv_folds":CV_FOLDS,"cv_results":cv_summary,
                   "best_parameters":search.best_params_,
                   "best_cv_average_precision":float(search.best_score_),
                   "test_results":model_results}
        json_dump(payload, METRICS / f"rf_metrics_{split}.json")

    pd.DataFrame(all_rows).to_csv(METRICS / "random_forest_metrics_long.csv", index=False)
    print("\nRandom Forest runs complete.")

if __name__ == "__main__":
    main()


"""XGBoost experiments: stratified 80:20 and 70:30."""
import argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import dump
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.metrics import (confusion_matrix, classification_report, roc_curve,
    precision_recall_curve, roc_auc_score, average_precision_score)
from sklearn.pipeline import Pipeline
from ml_common import (PLOTS, METRICS, MODELS, RANDOM_STATE, SPLITS,
    CV_FOLDS, ensure_dirs, load_xy, make_preprocessor, metrics_dict, json_dump)

def make_model(X, estimator):
    return Pipeline([("preprocessor", make_preprocessor(X)), ("model", estimator)])

def base_xgb():
    return XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=3,
        subsample=1.0, colsample_bytree=1.0, random_state=RANDOM_STATE,
        eval_metric="logloss", objective="binary:logistic", n_jobs=1)

def save_curves(y, probs, prefix, title):
    plt.figure(figsize=(7,5))
    for name,p in probs.items():
        fpr,tpr,_=roc_curve(y,p)
        plt.plot(fpr,tpr,label=f"{name} (AUC={roc_auc_score(y,p):.3f})")
    plt.plot([0,1],[0,1],"--",label="Chance")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title(title+" - ROC"); plt.legend(); plt.tight_layout()
    plt.savefig(PLOTS/f"{prefix}_roc.png",dpi=250); plt.close()
    plt.figure(figsize=(7,5))
    for name,p in probs.items():
        pr,rc,_=precision_recall_curve(y,p)
        plt.plot(rc,pr,label=name)
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(title+" - Precision-Recall"); plt.legend(); plt.tight_layout()
    plt.savefig(PLOTS/f"{prefix}_pr.png",dpi=250); plt.close()

def save_importance(pipe,prefix,title):
    names=pipe.named_steps["preprocessor"].get_feature_names_out()
    values=pipe.named_steps["model"].feature_importances_
    frame=pd.DataFrame({"feature":names,"importance":values}).sort_values("importance",ascending=False)
    frame.to_csv(METRICS/f"{prefix}_feature_importance.csv",index=False)
    plt.figure(figsize=(9,6))
    sns.barplot(data=frame.head(20),x="importance",y="feature",color="darkorange")
    plt.title(title); plt.xlabel("Feature importance"); plt.ylabel("Feature")
    plt.tight_layout(); plt.savefig(PLOTS/f"{prefix}_feature_importance.png",dpi=250); plt.close()

def round_validation(Xcore,ycore,Xval,yval,split):
    prep=make_preprocessor(Xcore)
    a=prep.fit_transform(Xcore)
    b=prep.transform(Xval)
    estimator=XGBClassifier(n_estimators=500,learning_rate=0.05,max_depth=3,
        subsample=0.9,colsample_bytree=0.9,random_state=RANDOM_STATE,
        eval_metric="logloss",objective="binary:logistic",n_jobs=1)
    estimator.fit(a,ycore,verbose=False)
    rows=[]
    for n in [25,50,100,150,200,300,400,500]:
        p=estimator.predict_proba(b,iteration_range=(0,n))[:,1]
        rows.append({"boosting_rounds":n,"roc_auc":roc_auc_score(yval,p),
                     "pr_auc":average_precision_score(yval,p)})
    frame=pd.DataFrame(rows)
    frame.to_csv(METRICS/f"xgb_round_validation_{split}.csv",index=False)
    plt.figure(figsize=(8,5))
    plt.plot(frame.boosting_rounds,frame.roc_auc,marker="o",label="ROC-AUC")
    plt.plot(frame.boosting_rounds,frame.pr_auc,marker="s",label="PR-AUC")
    plt.xlabel("Boosting rounds"); plt.ylabel("Validation score")
    plt.title(f"XGBoost Validation Performance vs Boosting Rounds ({split})")
    plt.legend(); plt.tight_layout()
    plt.savefig(PLOTS/f"xgb_round_validation_{split}.png",dpi=250); plt.close()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--target",default=None)
    args=parser.parse_args()
    ensure_dirs()
    X,y,target=load_xy(args.target)
    all_rows=[]

    for split,test_size in SPLITS.items():
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,
            stratify=y,random_state=RANDOM_STATE)
        if ytr.value_counts().min()<CV_FOLDS:
            raise ValueError("Minority class has too few training samples for 5-fold CV.")
        Xcore,Xval,ycore,yval=train_test_split(Xtr,ytr,test_size=0.20,
            stratify=ytr,random_state=RANDOM_STATE)
        round_validation(Xcore,ycore,Xval,yval,split)

        cv=StratifiedKFold(n_splits=CV_FOLDS,shuffle=True,random_state=RANDOM_STATE)
        scoring={"accuracy":"accuracy","precision":"precision","recall":"recall",
                 "f1":"f1","roc_auc":"roc_auc","pr_auc":"average_precision"}
        default=make_model(Xtr,base_xgb())
        cv_result=cross_validate(default,Xtr,ytr,cv=cv,scoring=scoring,
                                 n_jobs=1,return_train_score=False)
        cv_summary={k.replace("test_",""):{"mean":float(np.mean(v)),"std":float(np.std(v))}
                    for k,v in cv_result.items() if k.startswith("test_")}
        json_dump(cv_summary,METRICS/f"xgb_cv_{split}.json")
        default.fit(Xtr,ytr)

        ratio=float((ytr==0).sum()/max((ytr==1).sum(),1))
        params={
            "model__n_estimators":[100,200,300,400,500],
            "model__max_depth":[2,3,4,5,6],
            "model__learning_rate":[0.01,0.03,0.05,0.1,0.2],
            "model__subsample":[0.6,0.7,0.8,0.9,1.0],
            "model__colsample_bytree":[0.6,0.7,0.8,0.9,1.0],
            "model__min_child_weight":[1,2,3,5,7],
            "model__gamma":[0,0.1,0.2,0.5],
            "model__reg_lambda":[0.5,1,2,5,10],
            "model__scale_pos_weight":[1.0,ratio]
        }
        search=RandomizedSearchCV(make_model(Xtr,base_xgb()),params,n_iter=2,
            scoring="average_precision",cv=cv,random_state=RANDOM_STATE,
            n_jobs=1,refit=True,verbose=0)
        search.fit(Xtr,ytr)
        tuned=search.best_estimator_

        model_results,probability_dict={},{}
        for name,model in [("default",default),("tuned",tuned)]:
            pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
            scores=metrics_dict(yte,pred,prob)
            model_results[name]=scores; probability_dict[name]=prob
            print(f"\nXGBoost {split} {name}:\n",json.dumps(scores,indent=2))
            print("\nConfusion matrix:\n",confusion_matrix(yte,pred))
            report=classification_report(yte,pred,zero_division=0,output_dict=True)
            json_dump(report,METRICS/f"xgb_classification_report_{name}_{split}.json")
            json_dump({"confusion_matrix":confusion_matrix(yte,pred).tolist()},
                      METRICS/f"xgb_confusion_{name}_{split}.json")
            cm=confusion_matrix(yte,pred)
            plt.figure(figsize=(5,4))
            sns.heatmap(cm,annot=True,fmt="d",cmap="Oranges",
                xticklabels=["Predicted 0","Predicted 1"],
                yticklabels=["Actual 0","Actual 1"])
            plt.title(f"XGBoost {name.title()} Confusion Matrix ({split})")
            plt.tight_layout(); plt.savefig(PLOTS/f"xgb_confusion_{name}_{split}.png",dpi=250); plt.close()
            dump(model,MODELS/f"xgboost_{name}_{split}.joblib")
            save_importance(model,f"xgb_{name}_{split}",
                f"XGBoost {name.title()} Feature Importance ({split})")
            for metric,value in scores.items():
                all_rows.append({"model":"XGBoost","split":split,
                    "configuration":name,"metric":metric,"value":value})

        save_curves(yte,probability_dict,f"xgb_{split}",f"XGBoost {split}")
        payload={"model":"XGBoost","target":target,"split":split,
            "test_size":test_size,"random_state":RANDOM_STATE,"cv_folds":CV_FOLDS,
            "cv_results":cv_summary,"best_parameters":search.best_params_,
            "best_cv_average_precision":float(search.best_score_),
            "test_results":model_results}
        json_dump(payload,METRICS/f"xgb_metrics_{split}.json")

    pd.DataFrame(all_rows).to_csv(METRICS/"xgboost_metrics_long.csv",index=False)
    print("\nXGBoost runs complete.")

if __name__=="__main__":
    main()


"""Combine saved Random Forest and XGBoost test metrics and plot comparisons."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ml_common import METRICS, PLOTS, ensure_dirs

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--show",action="store_true",
                        help="Print the comparison table.")
    args=parser.parse_args()
    ensure_dirs()
    inputs=[
        METRICS/"random_forest_metrics_long.csv",
        METRICS/"xgboost_metrics_long.csv"
    ]
    missing=[str(p) for p in inputs if not p.exists()]
    if missing:
        raise FileNotFoundError("Run both model scripts first. Missing: "+", ".join(missing))
    df=pd.concat([pd.read_csv(p) for p in inputs],ignore_index=True)
    wide=df.pivot_table(index=["split","metric"],
        columns=["model","configuration"],values="value").reset_index()
    wide.columns = [
        "_".join(str(part) for part in col if str(part) != "")
        if isinstance(col, tuple) else str(col)
        for col in wide.columns
    ]
    df.to_csv(METRICS/"model_comparison_long.csv",index=False)
    wide.to_csv(METRICS/"model_comparison.csv",index=False)

    if args.show:
        print("\nMODEL COMPARISON (test metrics)")
        print(wide.to_string(index=False))

    sns.set_theme(style="whitegrid")
    metrics=["accuracy","precision","recall","f1","roc_auc","pr_auc"]
    for split in sorted(df["split"].unique()):
        subset=df[df["split"]==split]
        fig,axes=plt.subplots(2,3,figsize=(15,8))
        axes=axes.flatten()
        for ax,metric in zip(axes,metrics):
            part=subset[subset["metric"]==metric]
            sns.barplot(data=part,x="model",y="value",hue="configuration",
                        ax=ax,errorbar=None)
            ax.set_title(metric.replace("_"," ").upper())
            ax.set_xlabel("")
            ax.set_ylabel("Test score")
            ax.set_ylim(0,1)
        fig.suptitle(f"Random Forest vs XGBoost - {split} Test Metrics")
        fig.tight_layout()
        fig.savefig(PLOTS/f"model_comparison_{split}.png",dpi=250,bbox_inches="tight")
        plt.close(fig)

    focus=df[df["metric"].isin(["recall","pr_auc"])]
    plt.figure(figsize=(10,5))
    sns.barplot(data=focus,x="metric",y="value",hue="model",
                errorbar=None, gap=0.1)
    plt.ylim(0,1)
    plt.title("Screening-Oriented Model Comparison: Recall and PR-AUC")
    plt.xlabel("Metric"); plt.ylabel("Test score")
    plt.tight_layout()
    plt.savefig(PLOTS/"model_comparison_screening_metrics.png",dpi=250)
    plt.close()
    print("Saved comparison table:",METRICS/"model_comparison.csv")
    print("Saved comparison plots in:",PLOTS)

if __name__=="__main__":
    main()
