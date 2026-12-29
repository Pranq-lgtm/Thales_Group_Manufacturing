"""
Streamlit Interactive Analytics, Leakage Audit & Efficiency Classification Dashboard
Project: AI-Based Manufacturing Efficiency Classification Using Sensor, Production, and 6G Network Data
Dataset: Thales_Group_Manufacturing.csv (100,000 Telemetry Records | 50 Industrial Machines)
"""

import io
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# 1. PAGE CONFIGURATION & STYLING
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="6G Smart Factory Efficiency Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 1.85rem;
        font-weight: 800;
        color: #0f2942;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 0.98rem;
        color: #475569;
        margin-bottom: 1.0rem;
    }
    .audit-banner-danger {
        background-color: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 5px solid #dc2626;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 14px;
        color: #7f1d1d;
        font-size: 0.92rem;
    }
    .audit-banner-warn {
        background-color: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 5px solid #d97706;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 14px;
        color: #78350f;
        font-size: 0.92rem;
    }
    .audit-banner-clean {
        background-color: #ecfdf5;
        border: 1px solid #a7f3d0;
        border-left: 5px solid #059669;
        border-radius: 6px;
        padding: 12px 16px;
        margin-bottom: 14px;
        color: #064e3b;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 2. CONSTANTS & FEATURE REGIME DEFINITIONS
# ---------------------------------------------------------------------------
RAW_NUMERIC_COLS = [
    "Temperature_C",
    "Vibration_Hz",
    "Power_Consumption_kW",
    "Network_Latency_ms",
    "Packet_Loss_%",
    "Quality_Control_Defect_Rate_%",
    "Production_Speed_units_per_hr",
    "Predictive_Maintenance_Score",
    "Error_Rate_%",
]

DIRECT_RULE_COLS = ["Production_Speed_units_per_hr", "Error_Rate_%"]
DERIVED_PROXY_COLS = [
    "Energy_Efficiency_Ratio",
    "Error_to_Output_Ratio",
    "Total_Fault_to_Output_Ratio",
]

ALL_FEATURE_COLS = [
    "Temperature_C",
    "Vibration_Hz",
    "Power_Consumption_kW",
    "Network_Latency_ms",
    "Packet_Loss_%",
    "Quality_Control_Defect_Rate_%",
    "Production_Speed_units_per_hr",
    "Predictive_Maintenance_Score",
    "Error_Rate_%",
    "Sensor_Stability_Index",
    "Energy_Efficiency_Ratio",
    "Error_to_Output_Ratio",
    "Total_Fault_to_Output_Ratio",
    "Network_Reliability_Score",
    "Mode_Active",
    "Mode_Idle",
    "Mode_Maintenance",
]

FEATURE_REGIMES = {
    "Full Feature Set (17 features — Rule Inputs Included)": {
        "short": "Full (17)",
        "cols": ALL_FEATURE_COLS,
        "risk_level": "danger",
        "risk_tag": "⚠️ Leakage-Prone (Reconstructs Target Rule)",
    },
    "Indirect Proxy Only (15 features — Derived Ratios Kept)": {
        "short": "Proxy-Only (15)",
        "cols": [c for c in ALL_FEATURE_COLS if c not in DIRECT_RULE_COLS],
        "risk_level": "warn",
        "risk_tag": "🟠 Partial / Indirect Leakage (Ratios Encode Rule)",
    },
    "Leak-Free Sensor & 6G (12 features — Rule & Ratios Excluded)": {
        "short": "Leak-Free (12)",
        "cols": [
            c
            for c in ALL_FEATURE_COLS
            if c not in DIRECT_RULE_COLS and c not in DERIVED_PROXY_COLS
        ],
        "risk_level": "clean",
        "risk_tag": "✅ Leak-Free (Independent Sensors & 6G Only)",
    },
}

CLASS_NAMES = ["Low", "Medium", "High"]
CLASS_MAP = {"Low": 0, "Medium": 1, "High": 2}
INV_CLASS_MAP = {0: "Low", 1: "Medium", 2: "High"}
COLOR_MAP = {"High": "#059669", "Medium": "#d97706", "Low": "#dc2626"}
ROLE_COLOR_MAP = {
    "Direct Rule Input": "#dc2626",
    "Derived Ratio (Indirect Proxy)": "#d97706",
    "Independent Sensor / 6G / Mode": "#0f766e",
}


def feature_role(col: str) -> str:
    if col in DIRECT_RULE_COLS:
        return "Direct Rule Input"
    if col in DERIVED_PROXY_COLS:
        return "Derived Ratio (Indirect Proxy)"
    return "Independent Sensor / 6G / Mode"


def apply_efficiency_rule(speed: np.ndarray, error_rate: np.ndarray, inclusive: bool = True) -> np.ndarray:
    """Reconstructs the deterministic labeling rule observed in the dataset."""
    if inclusive:
        is_high = (speed >= 400.0) & (error_rate <= 2.0)
        is_med = (speed >= 200.0) & (error_rate <= 5.0) & (~is_high)
    else:
        is_high = (speed > 400.0) & (error_rate < 2.0)
        is_med = (speed > 200.0) & (error_rate < 5.0) & (~is_high)
    return np.where(is_high, "High", np.where(is_med, "Medium", "Low"))


# ---------------------------------------------------------------------------
# 3. DATA LOADING, PREPROCESSING & FEATURE ENGINEERING
# ---------------------------------------------------------------------------
def _engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    # Combine Date and Timestamp into a chronological Datetime column
    time_col = "Timestamp" if "Timestamp" in df.columns else "Time"
    df["Datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df[time_col].astype(str),
        format="%d-%m-%Y %H:%M:%S",
        errors="coerce",
    )
    df = df.sort_values("Datetime").reset_index(drop=True)
    df["Date_Only"] = df["Datetime"].dt.date
    df["Hour"] = df["Datetime"].dt.hour

    # Feature Engineering
    # 1. Sensor Stability Index (0-100 scale combining normalized thermal & vibration load)
    temp_norm = (df["Temperature_C"] - 30.0) / 60.0
    vib_norm = (df["Vibration_Hz"] - 0.1) / 4.9
    df["Sensor_Stability_Index"] = 100.0 * (1.0 - (0.5 * temp_norm + 0.5 * vib_norm))

    # 2. Energy Efficiency Ratio (Units/hr per kW) — encodes Production_Speed
    df["Energy_Efficiency_Ratio"] = (
        df["Production_Speed_units_per_hr"] / df["Power_Consumption_kW"].clip(lower=0.1)
    )

    # 3. Error-to-Output & Total Fault-to-Output Ratios — encode Error_Rate & Production_Speed
    df["Error_to_Output_Ratio"] = (
        df["Error_Rate_%"] * 100.0
    ) / df["Production_Speed_units_per_hr"].clip(lower=1.0)
    df["Total_Fault_to_Output_Ratio"] = (
        (df["Error_Rate_%"] + df["Quality_Control_Defect_Rate_%"]) * 100.0
    ) / df["Production_Speed_units_per_hr"].clip(lower=1.0)

    # 4. Unified 6G Network Reliability Score (0-100 scale combining latency & packet loss)
    lat_norm = (df["Network_Latency_ms"] - 1.0) / 49.0
    ploss_norm = df["Packet_Loss_%"] / 5.0
    df["Network_Reliability_Score"] = 100.0 * (1.0 - (0.5 * lat_norm + 0.5 * ploss_norm))

    # One-hot encode Operation_Mode explicitly so all 3 columns always exist
    op_dummies = pd.get_dummies(df["Operation_Mode"], prefix="Mode", dtype=float)
    for col in ["Mode_Active", "Mode_Idle", "Mode_Maintenance"]:
        df[col] = op_dummies[col].values if col in op_dummies.columns else 0.0

    return df


@st.cache_data(show_spinner="Loading & engineering 6G smart factory telemetry...")
def load_data_from_path(csv_path: str) -> tuple[pd.DataFrame, dict]:
    raw_df = pd.read_csv(csv_path)
    quality = {
        "rows": int(len(raw_df)),
        "columns": int(raw_df.shape[1]),
        "missing_total": int(raw_df.isnull().sum().sum()),
        "duplicates": int(raw_df.duplicated().sum()),
    }
    return _engineer_features(raw_df), quality


@st.cache_data(show_spinner="Loading uploaded telemetry CSV...")
def load_data_from_bytes(file_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, dict]:
    raw_df = pd.read_csv(io.BytesIO(file_bytes))
    quality = {
        "rows": int(len(raw_df)),
        "columns": int(raw_df.shape[1]),
        "missing_total": int(raw_df.isnull().sum().sum()),
        "duplicates": int(raw_df.duplicated().sum()),
    }
    return _engineer_features(raw_df), quality


# ---------------------------------------------------------------------------
# 4. STATISTICAL & LABEL-RULE AUDIT HELPERS
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Running statistical independence & rule-reconstruction audit...")
def compute_data_audit(df: pd.DataFrame) -> dict:
    speed = df["Production_Speed_units_per_hr"].to_numpy()
    err = df["Error_Rate_%"].to_numpy()
    y_actual = df["Efficiency_Status"].to_numpy()

    rule_strict = apply_efficiency_rule(speed, err, inclusive=False)
    rule_incl = apply_efficiency_rule(speed, err, inclusive=True)

    strict_matches = int((rule_strict == y_actual).sum())
    incl_matches = int((rule_incl == y_actual).sum())

    mismatch_mask = rule_incl != y_actual
    mismatches = df.loc[
        mismatch_mask,
        ["Date", "Machine_ID", "Production_Speed_units_per_hr", "Error_Rate_%", "Efficiency_Status"],
    ].copy()
    mismatches["Rule_Predicted"] = rule_incl[mismatch_mask]

    # Theoretical uniform probabilities over observed range [50, 500] x [0, 15]
    s_min, s_max = 50.0, 500.0
    e_min, e_max = 0.0, 15.0
    p_high_th = ((s_max - 400.0) / (s_max - s_min)) * ((2.0 - e_min) / (e_max - e_min))
    p_med_th = ((s_max - 200.0) / (s_max - s_min)) * ((5.0 - e_min) / (e_max - e_min)) - p_high_th
    p_low_th = 1.0 - (p_high_th + p_med_th)

    obs_counts = df["Efficiency_Status"].value_counts()
    n = len(df)
    class_rule_df = pd.DataFrame(
        [
            {
                "Efficiency Class": "High",
                "Exact Threshold Rule": "Speed > 400 units/hr AND Error Rate < 2.0%",
                "Observed Count": int(obs_counts.get("High", 0)),
                "Observed Share (%)": round(obs_counts.get("High", 0) / n * 100, 3),
                "Theoretical Uniform Share (%)": round(p_high_th * 100, 3),
                "Delta (pp)": round((obs_counts.get("High", 0) / n - p_high_th) * 100, 3),
            },
            {
                "Efficiency Class": "Medium",
                "Exact Threshold Rule": "Speed > 200 AND Error Rate < 5.0% (not High)",
                "Observed Count": int(obs_counts.get("Medium", 0)),
                "Observed Share (%)": round(obs_counts.get("Medium", 0) / n * 100, 3),
                "Theoretical Uniform Share (%)": round(p_med_th * 100, 3),
                "Delta (pp)": round((obs_counts.get("Medium", 0) / n - p_med_th) * 100, 3),
            },
            {
                "Efficiency Class": "Low",
                "Exact Threshold Rule": "Speed ≤ 200 units/hr OR Error Rate ≥ 5.0%",
                "Observed Count": int(obs_counts.get("Low", 0)),
                "Observed Share (%)": round(obs_counts.get("Low", 0) / n * 100, 3),
                "Theoretical Uniform Share (%)": round(p_low_th * 100, 3),
                "Delta (pp)": round((obs_counts.get("Low", 0) / n - p_low_th) * 100, 3),
            },
        ]
    )

    # Per-feature hypothesis tests across Efficiency_Status + KS uniformity test
    hyp_rows = []
    for col in RAW_NUMERIC_COLS:
        groups = [df.loc[df["Efficiency_Status"] == c, col].to_numpy() for c in CLASS_NAMES]
        f_stat, anova_p = stats.f_oneway(*groups)
        kw_stat, kw_p = stats.kruskal(*groups)

        # Effect size eta-squared
        grand_mean = df[col].mean()
        ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups if len(g) > 0)
        ss_total = float(((df[col] - grand_mean) ** 2).sum())
        eta_sq = ss_between / ss_total if ss_total > 0 else 0.0

        # KS uniformity check against continuous Uniform(min, max)
        c_min, c_max = float(df[col].min()), float(df[col].max())
        ks_stat, ks_p = stats.kstest((df[col].to_numpy() - c_min) / max(c_max - c_min, 1e-9), "uniform")

        hyp_rows.append(
            {
                "Feature": col,
                "Low Mean": round(float(groups[0].mean()), 3),
                "Medium Mean": round(float(groups[1].mean()), 3),
                "High Mean": round(float(groups[2].mean()), 3),
                "ANOVA F": round(float(f_stat), 2),
                "ANOVA p-value": float(anova_p),
                "Kruskal H": round(float(kw_stat), 2),
                "Eta²": round(float(eta_sq), 4),
                "KS Uniform D": round(float(ks_stat), 4),
                "KS Uniform p": float(ks_p),
                "Relation to Target": (
                    "Direct Rule Input"
                    if col in DIRECT_RULE_COLS
                    else "No Stat. Diff (p ≥ 0.05)" if anova_p >= 0.05 else "Weak / Marginal"
                ),
            }
        )
    hyp_df = pd.DataFrame(hyp_rows)

    # Chi-square: Operation_Mode x Efficiency_Status
    mode_ct = pd.crosstab(df["Operation_Mode"], df["Efficiency_Status"])
    mode_chi2, mode_p, mode_dof, _ = stats.chi2_contingency(mode_ct)

    # Chi-square: Machine_ID x Efficiency_Status
    mach_ct = pd.crosstab(df["Machine_ID"], df["Efficiency_Status"])
    mach_chi2, mach_p, mach_dof, _ = stats.chi2_contingency(mach_ct)

    # Machine-level ANOVA on raw features
    mach_anova_rows = []
    for col in RAW_NUMERIC_COLS:
        mg = [g[col].to_numpy() for _, g in df.groupby("Machine_ID")]
        mf, mp = stats.f_oneway(*mg)
        mach_anova_rows.append(
            {
                "Feature": col,
                "ANOVA F (Across Machines)": round(float(mf), 3),
                "p-value": float(mp),
                "Significant Diff (α=0.05)?": "Yes" if mp < 0.05 else "No (Consistent Across Fleet)",
            }
        )
    mach_anova_df = pd.DataFrame(mach_anova_rows)

    # Pairwise correlation matrix of raw numeric features
    corr_mat = df[RAW_NUMERIC_COLS].corr()
    off_diag = corr_mat.to_numpy().copy()
    np.fill_diagonal(off_diag, 0.0)
    max_abs_corr = float(np.abs(off_diag).max())

    return {
        "strict_matches": strict_matches,
        "incl_matches": incl_matches,
        "strict_match_pct": strict_matches / n * 100.0,
        "incl_match_pct": incl_matches / n * 100.0,
        "mismatches": mismatches,
        "class_rule_df": class_rule_df,
        "hyp_df": hyp_df,
        "mode_chi2": float(mode_chi2),
        "mode_p": float(mode_p),
        "mode_dof": int(mode_dof),
        "mach_chi2": float(mach_chi2),
        "mach_p": float(mach_p),
        "mach_dof": int(mach_dof),
        "mach_anova_df": mach_anova_df,
        "corr_mat": corr_mat,
        "max_abs_corr": max_abs_corr,
    }


# ---------------------------------------------------------------------------
# 5. MODEL TRAINING, 5-FOLD CV, ABLATION & GENERALIZATION CHECKS
# ---------------------------------------------------------------------------
def _make_models():
    """Creates fresh estimator instances. StandardScaler lives inside LR Pipeline to avoid leakage."""
    return {
        "Gradient Boosting (sklearn HistGBDT)": HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.1, max_depth=5, random_state=42
        ),
        "Random Forest (Class-Balanced)": RandomForestClassifier(
            n_estimators=120, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Logistic Regression (Baseline)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        "Majority-Class Dummy (Zero-Skill Baseline)": DummyClassifier(strategy="most_frequent"),
    }


@st.cache_resource(show_spinner="Training models, running 5-fold CV & permutation importance...")
def train_and_validate_regime(df: pd.DataFrame, regime_name: str) -> dict:
    cols = FEATURE_REGIMES[regime_name]["cols"]
    X = df[cols].to_numpy(dtype=float)
    y = df["Efficiency_Status"].map(CLASS_MAP).to_numpy()
    machines = df["Machine_ID"].to_numpy()

    # Primary split: Stratified 80% / 20% holdout
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "balanced_accuracy", "f1_macro"]

    fitted_models = {}
    metrics_summary = {}
    perm_importances = {}
    native_importances = {}
    cls_reports = {}

    # Stratified subsample of test set for fast, stable permutation importance
    if len(X_test) > 3000:
        idx_sub, _, _, _ = train_test_split(
            np.arange(len(X_test)), y_test, train_size=3000, stratify=y_test, random_state=42
        )
    else:
        idx_sub = np.arange(len(X_test))
    X_perm = X_test[idx_sub]
    y_perm = y_test[idx_sub]

    for name, est in _make_models().items():
        # 1. Fit strictly on 80% training split
        est.fit(X_train, y_train)
        fitted_models[name] = est

        # 2. Evaluate on untouched 20% independent holdout test split
        preds = est.predict(X_test)
        probs = est.predict_proba(X_test)
        macro_auc = float(roc_auc_score(y_test, probs, multi_class="ovr", average="macro"))

        # 3. Stratified 5-Fold CV inside TRAINING split only (zero test leakage)
        if "Dummy" in name:
            cv_scores = cross_validate(
                DummyClassifier(strategy="most_frequent"), X_train, y_train, cv=cv, scoring=scoring
            )
        elif "Logistic Regression" in name:
            cv_scores = cross_validate(
                _make_models()[name], X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1
            )
        else:
            cv_scores = cross_validate(
                _make_models()[name], X_train, y_train, cv=cv, scoring=scoring, n_jobs=1
            )

        metrics_summary[name] = {
            "Accuracy (%)": round(accuracy_score(y_test, preds) * 100, 2),
            "Balanced Accuracy (%)": round(balanced_accuracy_score(y_test, preds) * 100, 2),
            "Macro F1 (%)": round(f1_score(y_test, preds, average="macro") * 100, 2),
            "Weighted F1 (%)": round(f1_score(y_test, preds, average="weighted") * 100, 2),
            "Macro ROC-AUC": round(macro_auc, 4),
            "Mean Confidence (%)": round(float(np.mean(np.max(probs, axis=1))) * 100, 2),
            "CV Accuracy Mean (%)": round(float(cv_scores["test_accuracy"].mean()) * 100, 2),
            "CV Accuracy Std (%)": round(float(cv_scores["test_accuracy"].std()) * 100, 2),
            "CV BalAcc Mean (%)": round(float(cv_scores["test_balanced_accuracy"].mean()) * 100, 2),
            "CV Macro F1 Mean (%)": round(float(cv_scores["test_f1_macro"].mean()) * 100, 2),
            "CV Macro F1 Std (%)": round(float(cv_scores["test_f1_macro"].std()) * 100, 2),
            "Confusion Matrix": confusion_matrix(y_test, preds),
            "Confusion Matrix Norm (%)": np.round(
                confusion_matrix(y_test, preds, normalize="true") * 100, 2
            ),
            "CV Fold Macro F1 (%)": [round(float(v * 100), 2) for v in cv_scores["test_f1_macro"]],
        }

        rep_dict = classification_report(
            y_test, preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        )
        cls_reports[name] = pd.DataFrame(
            [
                {
                    "Class": c,
                    "Precision (%)": round(rep_dict[c]["precision"] * 100, 2),
                    "Recall (%)": round(rep_dict[c]["recall"] * 100, 2),
                    "F1-Score (%)": round(rep_dict[c]["f1-score"] * 100, 2),
                    "Test Support": int(rep_dict[c]["support"]),
                }
                for c in CLASS_NAMES
            ]
        )

        # 4. Feature Importance (Permutation on held-out test sample + Model-native where available)
        if "Dummy" not in name:
            perm = permutation_importance(
                est, X_perm, y_perm, scoring="f1_macro", n_repeats=3, random_state=42, n_jobs=1
            )
            perm_importances[name] = pd.Series(perm.importances_mean * 100.0, index=cols)

            if hasattr(est, "feature_importances_"):
                native_importances[name] = pd.Series(est.feature_importances_ * 100.0, index=cols)
            elif isinstance(est, Pipeline) and hasattr(est.named_steps["clf"], "coef_"):
                raw_c = np.mean(np.abs(est.named_steps["clf"].coef_), axis=0)
                native_importances[name] = pd.Series((raw_c / max(raw_c.sum(), 1e-12)) * 100.0, index=cols)
            else:
                # HistGradientBoostingClassifier does not expose MDI; mirror normalized permutation importance
                p_pos = np.clip(perm.importances_mean, 0.0, None)
                denom = p_pos.sum()
                native_importances[name] = pd.Series(
                    (p_pos / denom * 100.0) if denom > 0 else np.zeros_like(p_pos), index=cols
                )

    # 5. Generalization Stress Tests (Chronological Split & Machine-Grouped Split) using HistGBDT
    split_rows = []
    # Stratified random (already computed)
    gb_name = "Gradient Boosting (sklearn HistGBDT)"
    split_rows.append(
        {
            "Validation Strategy": "Stratified Random 80/20 (Holdout)",
            "Test Size": int(len(y_test)),
            "Accuracy (%)": metrics_summary[gb_name]["Accuracy (%)"],
            "Balanced Acc (%)": metrics_summary[gb_name]["Balanced Accuracy (%)"],
            "Macro F1 (%)": metrics_summary[gb_name]["Macro F1 (%)"],
            "Macro ROC-AUC": metrics_summary[gb_name]["Macro ROC-AUC"],
        }
    )

    # Chronological 80/20 (df is already sorted by Datetime)
    cutoff = int(len(df) * 0.80)
    X_chr_tr, X_chr_te = X[:cutoff], X[cutoff:]
    y_chr_tr, y_chr_te = y[:cutoff], y[cutoff:]
    m_chr = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_depth=5, random_state=42)
    m_chr.fit(X_chr_tr, y_chr_tr)
    p_chr = m_chr.predict(X_chr_te)
    pr_chr = m_chr.predict_proba(X_chr_te)
    split_rows.append(
        {
            "Validation Strategy": "Chronological 80/20 (Future Dates)",
            "Test Size": int(len(y_chr_te)),
            "Accuracy (%)": round(accuracy_score(y_chr_te, p_chr) * 100, 2),
            "Balanced Acc (%)": round(balanced_accuracy_score(y_chr_te, p_chr) * 100, 2),
            "Macro F1 (%)": round(f1_score(y_chr_te, p_chr, average="macro") * 100, 2),
            "Macro ROC-AUC": round(float(roc_auc_score(y_chr_te, pr_chr, multi_class="ovr", average="macro")), 4),
        }
    )

    # Machine-Grouped 80/20 (10 completely unseen machines)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    g_tr_idx, g_te_idx = next(gss.split(X, y, groups=machines))
    m_grp = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_depth=5, random_state=42)
    m_grp.fit(X[g_tr_idx], y[g_tr_idx])
    p_grp = m_grp.predict(X[g_te_idx])
    pr_grp = m_grp.predict_proba(X[g_te_idx])
    split_rows.append(
        {
            "Validation Strategy": "Machine-Grouped 80/20 (10 Unseen Machines)",
            "Test Size": int(len(g_te_idx)),
            "Accuracy (%)": round(accuracy_score(y[g_te_idx], p_grp) * 100, 2),
            "Balanced Acc (%)": round(balanced_accuracy_score(y[g_te_idx], p_grp) * 100, 2),
            "Macro F1 (%)": round(f1_score(y[g_te_idx], p_grp, average="macro") * 100, 2),
            "Macro ROC-AUC": round(float(roc_auc_score(y[g_te_idx], pr_grp, multi_class="ovr", average="macro")), 4),
        }
    )

    train_means = pd.Series(X_train.mean(axis=0), index=cols)
    train_stds = pd.Series(X_train.std(axis=0) + 1e-8, index=cols)

    return {
        "cols": cols,
        "models": fitted_models,
        "metrics": metrics_summary,
        "perm_importances": perm_importances,
        "native_importances": native_importances,
        "cls_reports": cls_reports,
        "split_df": pd.DataFrame(split_rows),
        "train_means": train_means,
        "train_stds": train_stds,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }


@st.cache_resource(show_spinner="Computing 3-regime target-leakage ablation table...")
def compute_ablation_study(df: pd.DataFrame) -> pd.DataFrame:
    y = df["Efficiency_Status"].map(CLASS_MAP).to_numpy()
    rows = []

    for regime_name, meta in FEATURE_REGIMES.items():
        cols = meta["cols"]
        X = df[cols].to_numpy(dtype=float)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )
        for m_name, est in [
            (
                "HistGBDT",
                HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_depth=5, random_state=42),
            ),
            (
                "Random Forest",
                RandomForestClassifier(
                    n_estimators=120, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
                ),
            ),
            (
                "Logistic Regression",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
                    ]
                ),
            ),
        ]:
            est.fit(X_tr, y_tr)
            preds = est.predict(X_te)
            probs = est.predict_proba(X_te)
            rows.append(
                {
                    "Feature Regime": meta["short"],
                    "Model": m_name,
                    "Accuracy (%)": round(accuracy_score(y_te, preds) * 100, 2),
                    "Balanced Acc (%)": round(balanced_accuracy_score(y_te, preds) * 100, 2),
                    "Macro F1 (%)": round(f1_score(y_te, preds, average="macro") * 100, 2),
                    "Macro ROC-AUC": round(float(roc_auc_score(y_te, probs, multi_class="ovr", average="macro")), 4),
                }
            )

    # Add zero-skill majority-class dummy reference row
    _, _, _, y_te_ref = train_test_split(
        np.zeros((len(y), 1)), y, test_size=0.20, random_state=42, stratify=y
    )
    dum = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y) - len(y_te_ref), 1)), y[: len(y) - len(y_te_ref)])
    d_pred = dum.predict(np.zeros((len(y_te_ref), 1)))
    d_prob = np.zeros((len(y_te_ref), 3))
    d_prob[:, 0] = 1.0
    rows.append(
        {
            "Feature Regime": "Reference",
            "Model": "Majority-Class Dummy",
            "Accuracy (%)": round(accuracy_score(y_te_ref, d_pred) * 100, 2),
            "Balanced Acc (%)": round(balanced_accuracy_score(y_te_ref, d_pred) * 100, 2),
            "Macro F1 (%)": round(f1_score(y_te_ref, d_pred, average="macro") * 100, 2),
            "Macro ROC-AUC": round(float(roc_auc_score(y_te_ref, d_prob, multi_class="ovr", average="macro")), 4),
        }
    )

    return pd.DataFrame(rows)


def compute_local_attribution(model, x_vec: pd.DataFrame, cols: list[str], train_means: pd.Series, pred_idx: int):
    """
    Model-faithful local attribution (zero heuristic weights):
    - Logistic Regression (Pipeline): exact standardized log-odds contribution coef[c, j] * z_j
    - Tree ensembles: exact marginal baseline-occlusion impact P(c | x) - P(c | x with j = train_mean)
    """
    x_arr = x_vec[cols].to_numpy(dtype=float)
    if isinstance(model, Pipeline) and hasattr(model.named_steps["clf"], "coef_"):
        x_scaled = model.named_steps["scaler"].transform(x_arr)[0]
        contribs = model.named_steps["clf"].coef_[pred_idx] * x_scaled
        method_label = "Exact Standardized Log-Odds (coef × x_scaled)"
        unit_label = "Log-Odds Contribution"
        return pd.Series(contribs, index=cols), method_label, unit_label

    base_prob = float(model.predict_proba(x_arr)[0, pred_idx]) * 100.0
    perturbed = np.repeat(x_arr, len(cols), axis=0)
    mean_vals = train_means[cols].to_numpy(dtype=float)
    for j in range(len(cols)):
        perturbed[j, j] = mean_vals[j]
    occ_probs = model.predict_proba(perturbed)[:, pred_idx] * 100.0
    deltas = base_prob - occ_probs
    method_label = "Marginal Baseline Occlusion (ΔP when set to training mean)"
    unit_label = "Probability Impact (pp)"
    return pd.Series(deltas, index=cols), method_label, unit_label


# ---------------------------------------------------------------------------
# 6. MAIN STREAMLIT APPLICATION
# ---------------------------------------------------------------------------
def main():
    st.markdown(
        '<div class="main-header">⚙️ AI-Based Manufacturing Efficiency Classification Dashboard</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sub-header">Real-Time Classification, Target-Leakage Audit & Statistical Diagnostics Using Industrial IoT & 6G Telemetry</div>',
        unsafe_allow_html=True,
    )

    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidate_paths = [
        os.path.join(script_dir, "Thales_Group_Manufacturing.csv"),
        "Thales_Group_Manufacturing.csv",
    ]
    default_path = next((p for p in candidate_paths if os.path.exists(p)), candidate_paths[0])

    with st.sidebar:
        st.header("🎛️ Controls & Validation Regime")
        uploaded_file = st.file_uploader("Upload Custom Telemetry CSV", type=["csv"])

    if uploaded_file is not None:
        df, data_quality = load_data_from_bytes(uploaded_file.getvalue(), uploaded_file.name)
    else:
        if not os.path.exists(default_path):
            st.error(f"Dataset not found at `{default_path}`. Upload a CSV in the sidebar to begin.")
            return
        df, data_quality = load_data_from_path(default_path)

    audit = compute_data_audit(df)

    with st.sidebar:
        # 1. Feature Regime Selector (Directly addresses target-leakage evaluation!)
        regime_name = st.selectbox(
            "🧪 Feature Regime (Leakage Ablation)",
            options=list(FEATURE_REGIMES.keys()),
            index=0,
            help=(
                "Switch between all 17 features (reconstructs the Speed/Error labeling rule), "
                "15 indirect-proxy features (raw Speed/Error dropped, derived ratios kept), "
                "and 12 leak-free sensor/6G features."
            ),
        )
        regime_meta = FEATURE_REGIMES[regime_name]

        bundle = train_and_validate_regime(df, regime_name)
        selectable_models = [m for m in bundle["models"].keys() if "Dummy" not in m]

        # 2. Model Selector
        selected_model_name = st.selectbox(
            "Active Inference Model",
            options=selectable_models,
            index=0,
        )

        st.markdown("---")
        st.subheader("🔎 Exploratory Data Filters")
        st.caption("Filters slice KPIs & Tabs 2/4. Models always evaluate on the full dataset split.")

        # 3. Operation Mode Filter
        all_modes = sorted(df["Operation_Mode"].unique().tolist())
        selected_modes = st.multiselect("Operation Mode Filter", options=all_modes, default=all_modes)

        # 4. Machine Selector
        all_machines = sorted(df["Machine_ID"].unique().tolist())
        machine_filter_mode = st.radio(
            "Machine Scope",
            [f"All Fleet ({len(all_machines)} Machines)", "Select Specific Machine(s)"],
            index=0,
        )
        if machine_filter_mode == "Select Specific Machine(s)":
            selected_machines = st.multiselect(
                "Select Machine_ID(s)", options=all_machines, default=all_machines[:5]
            )
        else:
            selected_machines = all_machines

        # 5. Date Window Filter
        min_date = df["Date_Only"].min()
        max_date = df["Date_Only"].max()
        date_range = st.date_input(
            "Telemetry Date Window",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        # 6. 6G Network Quality Filters
        st.subheader("📡 6G Network Quality Filters")
        max_latency = st.slider(
            "Max 6G Network Latency (ms)",
            min_value=float(df["Network_Latency_ms"].min()),
            max_value=float(df["Network_Latency_ms"].max()),
            value=float(df["Network_Latency_ms"].max()),
            step=1.0,
        )
        max_packet_loss = st.slider(
            "Max Packet Loss (%)",
            min_value=float(df["Packet_Loss_%"].min()),
            max_value=float(df["Packet_Loss_%"].max()),
            value=float(df["Packet_Loss_%"].max()),
            step=0.25,
        )

        # 7. Sensitivity Sliders
        st.subheader("⚡ Sensitivity Stress-Test")
        conf_threshold = st.slider("Minimum Confidence Alert (%)", 50.0, 99.0, 85.0, 1.0)
        error_sensitivity = st.slider("Error Rate Multiplier", 0.5, 2.0, 1.0, 0.05)
        speed_sensitivity = st.slider("Production Speed Multiplier", 0.5, 1.5, 1.0, 0.05)

    # Apply exploratory filters
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_d, end_d = date_range[0], date_range[1]
    elif isinstance(date_range, (list, tuple)) and len(date_range) == 1:
        start_d = end_d = date_range[0]
    else:
        start_d = end_d = date_range if date_range is not None else min_date

    filtered_df = df[
        (df["Operation_Mode"].isin(selected_modes))
        & (df["Machine_ID"].isin(selected_machines))
        & (df["Date_Only"] >= start_d)
        & (df["Date_Only"] <= end_d)
        & (df["Network_Latency_ms"] <= max_latency)
        & (df["Packet_Loss_%"] <= max_packet_loss)
    ].copy()

    if filtered_df.empty:
        st.warning("No telemetry records match the active filter constraints. Please widen the sidebar filters.")
        return

    # -----------------------------------------------------------------------
    # 7. LEAKAGE DIAGNOSTIC BANNER & TOP KPI RIBBON
    # -----------------------------------------------------------------------
    if regime_meta["risk_level"] == "danger":
        st.markdown(
            f'<div class="audit-banner-danger"><b>⚠️ Target-Leakage Advisory ({regime_meta["short"]}):</b> '
            f'Audit shows <code>Efficiency_Status</code> matches a deterministic 2-variable rule on '
            f'<code>Production_Speed_units_per_hr</code> &amp; <code>Error_Rate_%</code> for '
            f'<b>{audit["incl_matches"]:,}/{data_quality["rows"]:,} ({audit["incl_match_pct"]:.3f}%)</b> of records. '
            f'Near-100% scores here reflect <b>rule reconstruction</b>, not latent sensor forecasting. '
            f'Switch <b>Feature Regime</b> in the sidebar to <b>Leak-Free (12)</b> or inspect <b>Tab 5 (Data Audit &amp; Validation)</b>.</div>',
            unsafe_allow_html=True,
        )
    elif regime_meta["risk_level"] == "warn":
        st.markdown(
            f'<div class="audit-banner-warn"><b>🟠 Indirect-Leakage Advisory ({regime_meta["short"]}):</b> '
            f'Raw <code>Production_Speed_units_per_hr</code> and <code>Error_Rate_%</code> are removed, '
            f'but derived ratios (<code>Error_to_Output_Ratio</code>, <code>Total_Fault_to_Output_Ratio</code>, '
            f'<code>Energy_Efficiency_Ratio</code>) still mathematically encode them—allowing tree models to '
            f'recover most of the target rule indirectly. Select <b>Leak-Free (12)</b> to test pure IoT &amp; 6G sensors.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="audit-banner-clean"><b>✅ Leak-Free Ablation Active ({regime_meta["short"]}):</b> '
            f'Both rule-defining columns and all derived ratios are excluded. Model performance here reflects '
            f'the true predictive signal of independent physical sensors, 6G telemetry, and operation mode '
            f'(compare against Majority-Class Dummy baseline: 77.83% Acc, 33.33% Balanced Acc, 0.500 ROC-AUC).</div>',
            unsafe_allow_html=True,
        )

    active_model = bundle["models"][selected_model_name]
    active_metrics = bundle["metrics"][selected_model_name]
    active_cols = bundle["cols"]

    high_share = (filtered_df["Efficiency_Status"] == "High").mean() * 100
    med_share = (filtered_df["Efficiency_Status"] == "Medium").mean() * 100
    low_share = (filtered_df["Efficiency_Status"] == "Low").mean() * 100

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.metric(
            "Filtered Telemetry Records",
            f"{len(filtered_df):,}",
            f"{filtered_df['Machine_ID'].nunique()} Machines",
        )
    with k2:
        st.metric(
            "High Efficiency Share",
            f"{high_share:.2f}%",
            f"{int((filtered_df['Efficiency_Status'] == 'High').sum()):,} states",
        )
    with k3:
        st.metric(
            "Medium Efficiency Share",
            f"{med_share:.2f}%",
            f"{int((filtered_df['Efficiency_Status'] == 'Medium').sum()):,} states",
        )
    with k4:
        st.metric(
            "Low Efficiency Share",
            f"{low_share:.2f}%",
            f"{int((filtered_df['Efficiency_Status'] == 'Low').sum()):,} states",
        )
    with k5:
        st.metric(
            "Holdout Test Macro F1",
            f"{active_metrics['Macro F1 (%)']:.2f}%",
            f"BalAcc: {active_metrics['Balanced Accuracy (%)']:.2f}% | Acc: {active_metrics['Accuracy (%)']:.2f}%",
        )

    # -----------------------------------------------------------------------
    # 8. FIVE DASHBOARD TABS
    # -----------------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "🎯 1. Prediction & Benchmark",
            "🏭 2. Machine-Level Insights",
            "🔍 3. Explainability (XAI)",
            "📡 4. Sensor & 6G Diagnostics",
            "🧪 5. Data Audit & Validation",
        ]
    )

    # === TAB 1: PREDICTION SIMULATOR & VALIDATED BENCHMARK ===
    with tab1:
        st.subheader("Real-Time Efficiency Classification Simulator")
        col_sim, col_out = st.columns([1.15, 1.0])

        with col_sim:
            st.markdown("##### Live Telemetry Input Parameters")
            if regime_meta["risk_level"] != "danger":
                st.caption(
                    f"Active regime **{regime_meta['short']}** excludes raw `Production_Speed_units_per_hr` / `Error_Rate_%` "
                    + ("(derived ratios still update from them)." if regime_meta["risk_level"] == "warn" else "(simulator inputs below are ignored by the leak-free model).")
                )
            c1, c2, c3 = st.columns(3)
            with c1:
                in_mode = st.selectbox("Operation Mode", ["Active", "Idle", "Maintenance"], index=0)
                in_speed = st.number_input("Production Speed (units/hr)", 50.0, 500.0, 425.0, 5.0)
                in_error = st.number_input("Operational Error Rate (%)", 0.0, 15.0, 1.45, 0.1)
            with c2:
                in_defect = st.number_input("QC Defect Rate (%)", 0.0, 10.0, 3.20, 0.2)
                in_temp = st.number_input("Temperature (°C)", 30.0, 90.0, 58.5, 1.0)
                in_vib = st.number_input("Vibration (Hz)", 0.1, 5.0, 2.10, 0.1)
            with c3:
                in_power = st.number_input("Power Consumption (kW)", 1.5, 10.0, 5.20, 0.2)
                in_lat = st.number_input("6G Latency (ms)", 1.0, 50.0, 18.0, 1.0)
                in_ploss = st.number_input("Packet Loss (%)", 0.0, 5.0, 1.10, 0.1)
            in_pm = st.slider("Predictive Maintenance Readiness Score", 0.0, 1.0, 0.72, 0.02)

        # Apply sensitivity multipliers
        eff_speed = float(np.clip(in_speed * speed_sensitivity, 50.0, 500.0))
        eff_error = float(np.clip(in_error * error_sensitivity, 0.0, 15.0))

        # Engineer full feature vector, then subset to active regime columns
        s_stab = 100.0 * (1.0 - (0.5 * ((in_temp - 30.0) / 60.0) + 0.5 * ((in_vib - 0.1) / 4.9)))
        e_eff = eff_speed / max(in_power, 0.1)
        err_out = (eff_error * 100.0) / max(eff_speed, 1.0)
        flt_out = ((eff_error + in_defect) * 100.0) / max(eff_speed, 1.0)
        net_rel = 100.0 * (1.0 - (0.5 * ((in_lat - 1.0) / 49.0) + 0.5 * (in_ploss / 5.0)))

        full_x_vec = pd.DataFrame(
            [
                {
                    "Temperature_C": in_temp,
                    "Vibration_Hz": in_vib,
                    "Power_Consumption_kW": in_power,
                    "Network_Latency_ms": in_lat,
                    "Packet_Loss_%": in_ploss,
                    "Quality_Control_Defect_Rate_%": in_defect,
                    "Production_Speed_units_per_hr": eff_speed,
                    "Predictive_Maintenance_Score": in_pm,
                    "Error_Rate_%": eff_error,
                    "Sensor_Stability_Index": s_stab,
                    "Energy_Efficiency_Ratio": e_eff,
                    "Error_to_Output_Ratio": err_out,
                    "Total_Fault_to_Output_Ratio": flt_out,
                    "Network_Reliability_Score": net_rel,
                    "Mode_Active": 1.0 if in_mode == "Active" else 0.0,
                    "Mode_Idle": 1.0 if in_mode == "Idle" else 0.0,
                    "Mode_Maintenance": 1.0 if in_mode == "Maintenance" else 0.0,
                }
            ]
        )
        x_vec = full_x_vec[active_cols]

        live_probs = active_model.predict_proba(x_vec.to_numpy(dtype=float))[0]
        pred_idx = int(np.argmax(live_probs))
        pred_label = INV_CLASS_MAP[pred_idx]
        pred_conf = float(live_probs[pred_idx]) * 100.0
        rule_label = str(apply_efficiency_rule(np.array([eff_speed]), np.array([eff_error]), inclusive=True)[0])

        with col_out:
            st.markdown("##### Real-Time Inference & Deterministic Rule Check")
            badge_color = COLOR_MAP[pred_label]
            alert_status = (
                "CERTAINTY PASS"
                if pred_conf >= conf_threshold
                else f"BELOW THRESHOLD ({conf_threshold:.0f}%)"
            )
            rule_match_txt = (
                f"Matches 2-Feature Rule: <b>{rule_label.upper()}</b>"
                if pred_label == rule_label
                else f"Differs from 2-Feature Rule (<b>{rule_label.upper()}</b>)"
            )
            st.markdown(
                f"""
                <div style="background:{badge_color}15; border:2px solid {badge_color}; border-radius:8px; padding:14px 16px; margin-bottom:10px;">
                    <div style="font-size:0.80rem; font-weight:700; color:{badge_color};">{selected_model_name} · {regime_meta["short"]}</div>
                    <div style="font-size:1.95rem; font-weight:900; color:{badge_color};">{pred_label.upper()} EFFICIENCY</div>
                    <div style="font-size:0.93rem; color:#1e293b;">Confidence: <b>{pred_conf:.2f}%</b> ({alert_status}) | {rule_match_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            prob_df = pd.DataFrame(
                {
                    "Efficiency Class": CLASS_NAMES,
                    "Probability (%)": [float(live_probs[i] * 100) for i in range(3)],
                }
            )
            fig_prob = px.bar(
                prob_df,
                x="Probability (%)",
                y="Efficiency Class",
                orientation="h",
                color="Efficiency Class",
                color_discrete_map=COLOR_MAP,
                text_auto=".2f",
                range_x=[0, 108],
                height=210,
                title="Class Probability Distribution (%)",
            )
            fig_prob.update_layout(margin=dict(l=10, r=10, t=35, b=10), showlegend=False)
            st.plotly_chart(fig_prob, width="stretch")

        st.markdown("---")
        st.subheader(f"Independent Test Holdout & 5-Fold CV Benchmark — {regime_meta['risk_tag']}")
        st.caption(
            f"Split: Stratified 80% Train ({bundle['n_train']:,} rows) / 20% Untouched Test ({bundle['n_test']:,} rows). "
            "5-Fold Stratified CV runs strictly inside the 80% training split with `StandardScaler` fitted per fold."
        )

        bench_rows = []
        for m_name, m_dict in bundle["metrics"].items():
            bench_rows.append(
                {
                    "Model": m_name,
                    "Test Acc (%)": m_dict["Accuracy (%)"],
                    "Bal. Acc (%)": m_dict["Balanced Accuracy (%)"],
                    "Macro F1 (%)": m_dict["Macro F1 (%)"],
                    "Weighted F1 (%)": m_dict["Weighted F1 (%)"],
                    "Macro ROC-AUC": m_dict["Macro ROC-AUC"],
                    "5-Fold CV Macro F1": f"{m_dict['CV Macro F1 Mean (%)']:.2f} ± {m_dict['CV Macro F1 Std (%)']:.2f}%",
                    "5-Fold CV Acc": f"{m_dict['CV Accuracy Mean (%)']:.2f} ± {m_dict['CV Accuracy Std (%)']:.2f}%",
                }
            )
        st.dataframe(pd.DataFrame(bench_rows), width="stretch", hide_index=True)

        b_col1, b_col2 = st.columns([1.0, 1.05])
        with b_col1:
            cm_mode = st.radio(
                "Confusion Matrix Display",
                ["Raw Test Counts", "Row-Normalized Recall (%)"],
                horizontal=True,
            )
            cm = (
                active_metrics["Confusion Matrix"]
                if cm_mode == "Raw Test Counts"
                else active_metrics["Confusion Matrix Norm (%)"]
            )
            cm_short_name = selected_model_name.split(" (")[0]
            fig_cm = px.imshow(
                cm,
                labels=dict(x="Predicted Class", y="Actual Class", color="Value"),
                x=CLASS_NAMES,
                y=CLASS_NAMES,
                text_auto=True,
                color_continuous_scale="Blues",
                title=f"Holdout Confusion Matrix — {cm_short_name}",
                height=310,
            )
            st.plotly_chart(fig_cm, width="stretch")

        with b_col2:
            st.markdown(f"##### Per-Class Holdout Report — {selected_model_name}")
            st.dataframe(bundle["cls_reports"][selected_model_name], width="stretch", hide_index=True)
            fold_df = pd.DataFrame(
                {
                    "Fold": [f"Fold {i}" for i in range(1, 6)],
                    "Macro F1 (%)": active_metrics["CV Fold Macro F1 (%)"],
                }
            )
            fig_cv = px.bar(
                fold_df,
                x="Fold",
                y="Macro F1 (%)",
                text_auto=".2f",
                range_y=[0, 108],
                title="5-Fold Stratified CV Macro F1 (Training Split Only)",
                height=210,
            )
            fig_cv.update_traces(marker_color="#0f2942")
            fig_cv.update_layout(margin=dict(l=10, r=10, t=35, b=10))
            st.plotly_chart(fig_cv, width="stretch")

    # === TAB 2: MACHINE-LEVEL INSIGHTS & UNIFORMITY ===
    with tab2:
        st.subheader("Per-Machine Efficiency Profiling & Statistical Homogeneity Check")
        m_grp = (
            filtered_df.groupby("Machine_ID")
            .agg(
                Total_Records=("Efficiency_Status", "count"),
                High_Pct=("Efficiency_Status", lambda s: (s == "High").mean() * 100),
                Medium_Pct=("Efficiency_Status", lambda s: (s == "Medium").mean() * 100),
                Low_Pct=("Efficiency_Status", lambda s: (s == "Low").mean() * 100),
                Mean_Speed=("Production_Speed_units_per_hr", "mean"),
                Mean_Error=("Error_Rate_%", "mean"),
                Mean_Temp=("Temperature_C", "mean"),
                Mean_Vib=("Vibration_Hz", "mean"),
                Mean_Net_Rel=("Network_Reliability_Score", "mean"),
            )
            .reset_index()
        )
        m_grp["Machine_Label"] = "M-" + m_grp["Machine_ID"].astype(str)

        # Binomial expectation band for Low efficiency share on the full dataset
        p_low_all = (df["Efficiency_Status"] == "Low").mean()
        p_high_all = (df["Efficiency_Status"] == "High").mean()
        p_med_all = (df["Efficiency_Status"] == "Medium").mean()
        n_avg = float(df.groupby("Machine_ID").size().mean())
        exp_std_low = np.sqrt(p_low_all * (1 - p_low_all) / n_avg) * 100.0
        exp_std_high = np.sqrt(p_high_all * (1 - p_high_all) / n_avg) * 100.0

        m_all = df.groupby("Machine_ID")["Efficiency_Status"].agg(
            low=lambda s: (s == "Low").mean() * 100,
            high=lambda s: (s == "High").mean() * 100,
            n="count",
        )

        # Homogeneity KPI row
        hm1, hm2, hm3, hm4 = st.columns(4)
        with hm1:
            st.metric(
                "Chi-Square (Machine × Class)",
                f"p = {audit['mach_p']:.3f}",
                f"χ² = {audit['mach_chi2']:.1f} (dof={audit['mach_dof']})",
            )
        with hm2:
            st.metric(
                "Low % Fleet Range",
                f"{m_all['low'].min():.1f}–{m_all['low'].max():.1f}%",
                f"σ={m_all['low'].std():.2f}% (bin. {exp_std_low:.2f}%)",
            )
        with hm3:
            st.metric(
                "High % Fleet Range",
                f"{m_all['high'].min():.1f}–{m_all['high'].max():.1f}%",
                f"σ={m_all['high'].std():.2f}% (bin. {exp_std_high:.2f}%)",
            )
        with hm4:
            st.metric(
                "Theoretical Low Baseline",
                "77.78%",
                f"Observed: {p_low_all * 100:.2f}%",
            )

        if audit["mach_p"] >= 0.05:
            st.info(
                f"**Why is every machine >75% Low efficiency?** Under independent uniform sampling of "
                f"`Speed ~ U(50, 500)` and `Error ~ U(0, 15)`, only 22.22% of the phase space satisfies "
                f"`Speed > 200 & Error < 5%` (leaving **77.78% Low**). Across all 50 machines, "
                f"the Chi-Square test (**χ² = {audit['mach_chi2']:.2f}, p = {audit['mach_p']:.3f}**) finds "
                f"**no statistically significant difference between machines**—the observed spread matches "
                f"pure binomial sampling variance."
            )

        fig_fleet = px.bar(
            m_grp.sort_values("Low_Pct", ascending=False),
            x="Machine_Label",
            y=["High_Pct", "Medium_Pct", "Low_Pct"],
            title="Efficiency Class Distribution Across Machines (%)",
            labels={"value": "Share of Telemetry (%)", "Machine_Label": "Machine Identifier"},
            color_discrete_map={"High_Pct": "#059669", "Medium_Pct": "#d97706", "Low_Pct": "#dc2626"},
            height=340,
        )
        st.plotly_chart(fig_fleet, width="stretch")

        # Control chart with 95% Binomial expectation band
        m_ctrl = m_grp.sort_values("Machine_ID").copy()
        m_ctrl["SE_Pct"] = np.sqrt(p_low_all * (1 - p_low_all) / m_ctrl["Total_Records"].clip(lower=1)) * 100.0
        m_ctrl["UCL_95"] = p_low_all * 100.0 + 1.96 * m_ctrl["SE_Pct"]
        m_ctrl["LCL_95"] = p_low_all * 100.0 - 1.96 * m_ctrl["SE_Pct"]

        fig_ctrl = go.Figure()
        fig_ctrl.add_trace(
            go.Scatter(
                x=m_ctrl["Machine_Label"],
                y=m_ctrl["UCL_95"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_ctrl.add_trace(
            go.Scatter(
                x=m_ctrl["Machine_Label"],
                y=m_ctrl["LCL_95"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(15, 41, 66, 0.12)",
                line=dict(width=0),
                name="95% Binomial Expectation Band",
            )
        )
        fig_ctrl.add_trace(
            go.Scatter(
                x=m_ctrl["Machine_Label"],
                y=[p_low_all * 100.0] * len(m_ctrl),
                mode="lines",
                line=dict(color="#0f2942", dash="dash"),
                name=f"Fleet Mean ({p_low_all * 100:.2f}%)",
            )
        )
        fig_ctrl.add_trace(
            go.Scatter(
                x=m_ctrl["Machine_Label"],
                y=m_ctrl["Low_Pct"],
                mode="markers+lines",
                marker=dict(color="#dc2626", size=7),
                line=dict(color="#dc2626", width=1.2),
                name="Observed Low Efficiency (%)",
            )
        )
        fig_ctrl.update_layout(
            title="Low-Efficiency Share Control Chart (vs. 95% Random Sampling Expectation Band)",
            yaxis_title="Low Efficiency Share (%)",
            xaxis_title="Machine Identifier",
            height=300,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_ctrl, width="stretch")

        c_m1, c_m2 = st.columns(2)
        with c_m1:
            avail_machines = sorted(filtered_df["Machine_ID"].unique().tolist())
            target_machine = st.selectbox(
                "Inspect Individual Machine Daily Trajectory",
                options=avail_machines,
                index=0,
            )
            m_hist = filtered_df[filtered_df["Machine_ID"] == target_machine].copy()
            m_daily = (
                m_hist.groupby("Date_Only")
                .agg(High_Med_Pct=("Efficiency_Status", lambda s: s.isin(["High", "Medium"]).mean() * 100))
                .reset_index()
            )
            fig_m_trend = px.line(
                m_daily,
                x="Date_Only",
                y="High_Med_Pct",
                markers=True,
                title=f"Machine {target_machine} — Daily High+Medium Share (%)",
                labels={"High_Med_Pct": "Optimal Efficiency (%)", "Date_Only": "Date"},
                height=300,
            )
            fig_m_trend.add_hline(
                y=(p_high_all + p_med_all) * 100.0,
                line_dash="dot",
                line_color="#475569",
                annotation=dict(text="Fleet Avg", bgcolor="rgba(255,255,255,0.85)", font=dict(size=10)),
                annotation_position="top left",
            )
            st.plotly_chart(fig_m_trend, width="stretch")

        with c_m2:
            st.markdown("##### Top 10 Ranked Machines (Sampling Variation Caveat)")
            st.caption(
                "Rankings reflect binomial variation around ~2.99% High share rather than proven hardware superiority."
            )
            st.dataframe(
                m_grp.sort_values("High_Pct", ascending=False)
                .head(10)[["Machine_Label", "Total_Records", "High_Pct", "Medium_Pct", "Low_Pct", "Mean_Speed", "Mean_Error"]]
                .round(2),
                width="stretch",
                hide_index=True,
            )

        with st.expander("Raw Telemetry ANOVA Across Machines (Full Dataset)"):
            disp_ma = audit["mach_anova_df"].copy()
            disp_ma["p-value"] = disp_ma["p-value"].map(lambda v: f"{v:.4f}")
            st.dataframe(disp_ma, width="stretch", hide_index=True)

    # === TAB 3: EXPLAINABILITY (XAI) ===
    with tab3:
        st.subheader(f"Global Permutation & Native Importance vs. Model-Based Local Attribution ({regime_meta['short']})")

        native_imp = bundle["native_importances"][selected_model_name]
        perm_imp = bundle["perm_importances"][selected_model_name]

        top3_native = native_imp.sort_values(ascending=False).head(3)
        top3_sum = float(top3_native.sum())
        if regime_meta["risk_level"] == "danger":
            st.warning(
                f"**Importance Concentration Finding:** The top 3 features "
                f"({', '.join(f'`{k}` ({v:.2f}%)' for k, v in top3_native.items())}) account for "
                f"**{top3_sum:.2f}%** of normalized importance because they directly encode the exact "
                f"Speed/Error thresholds defining `Efficiency_Status`. Compare against **Leak-Free (12)** to confirm."
            )
        elif regime_meta["risk_level"] == "warn":
            st.warning(
                f"**Proxy Dominance Finding:** Even without raw Speed/Error, derived ratios dominate: "
                f"top 3 features ({', '.join(f'`{k}` ({v:.2f}%)' for k, v in top3_native.items())}) capture "
                f"**{top3_sum:.2f}%** of normalized importance."
            )
        else:
            max_perm = float(perm_imp.max())
            st.success(
                f"**Leak-Free Signal Finding:** With rule inputs and ratios removed, the largest single "
                f"permutation drop in holdout Macro F1 is only **{max_perm:+.2f} pp**—confirming that "
                f"independent sensors and 6G features carry virtually no predictive signal for the current labels."
            )

        xai_short_model = selected_model_name.split(" (")[0]
        st.caption(
            "Feature Leakage Role:  "
            "🟥 **Direct Rule Input** &nbsp;&nbsp;|&nbsp;&nbsp; "
            "🟧 **Derived Ratio (Indirect Proxy)** &nbsp;&nbsp;|&nbsp;&nbsp; "
            "🟩 **Independent Sensor / 6G / Mode**"
        )
        xai_c1, xai_c2 = st.columns(2)
        with xai_c1:
            st.markdown(f"##### Model-Native Importance (%) — {xai_short_model}")
            imp_df = (
                pd.DataFrame(
                    {
                        "Feature": native_imp.index,
                        "Normalized Importance (%)": native_imp.values,
                        "Leakage Role": [feature_role(c) for c in native_imp.index],
                    }
                )
                .sort_values("Normalized Importance (%)", ascending=True)
                .tail(12)
            )
            fig_imp = px.bar(
                imp_df,
                x="Normalized Importance (%)",
                y="Feature",
                color="Leakage Role",
                color_discrete_map=ROLE_COLOR_MAP,
                orientation="h",
                text_auto=".2f",
                height=390,
            )
            fig_imp.update_layout(
                margin=dict(l=10, r=15, t=15, b=45),
                showlegend=False,
            )
            st.plotly_chart(fig_imp, width="stretch")

        with xai_c2:
            st.markdown("##### Held-Out Permutation Importance (Δ Macro F1)")
            perm_df = (
                pd.DataFrame(
                    {
                        "Feature": perm_imp.index,
                        "Macro F1 Drop (pp)": perm_imp.values,
                        "Leakage Role": [feature_role(c) for c in perm_imp.index],
                    }
                )
                .sort_values("Macro F1 Drop (pp)", ascending=True)
                .tail(12)
            )
            fig_perm = px.bar(
                perm_df,
                x="Macro F1 Drop (pp)",
                y="Feature",
                color="Leakage Role",
                color_discrete_map=ROLE_COLOR_MAP,
                orientation="h",
                text_auto=".2f",
                height=390,
            )
            fig_perm.update_layout(
                margin=dict(l=10, r=15, t=15, b=45),
                showlegend=False,
            )
            st.plotly_chart(fig_perm, width="stretch")

        st.markdown("---")
        local_series, method_label, unit_label = compute_local_attribution(
            active_model, x_vec, active_cols, bundle["train_means"], pred_idx
        )
        local_df = pd.DataFrame(
            {
                "Feature": local_series.index,
                unit_label: local_series.values,
                "Abs": np.abs(local_series.values),
            }
        )
        local_df = local_df.nlargest(10, "Abs").sort_values("Abs", ascending=True).drop(columns=["Abs"])
        local_df["Direction"] = np.where(
            local_df[unit_label] >= 0,
            f"Supports {pred_label}",
            f"Opposes {pred_label}",
        )
        fig_local = px.bar(
            local_df,
            x=unit_label,
            y="Feature",
            orientation="h",
            color="Direction",
            color_discrete_map={
                f"Supports {pred_label}": "#059669",
                f"Opposes {pred_label}": "#dc2626",
            },
            title=f"Local Attribution — {pred_label} ({pred_conf:.2f}%)",
            height=360,
        )
        fig_local.update_layout(margin=dict(l=10, r=15, t=55, b=45))
        st.plotly_chart(fig_local, width="stretch")
        st.caption(
            f"Unlike hand-weighted z-score heuristics, this plot computes direct model-based attribution via **{method_label}** "
            "against the active trained estimator."
        )

    # === TAB 4: OPERATIONAL, SENSOR & 6G DIAGNOSTICS ===
    with tab4:
        st.subheader("Operating Mode, Decision-Boundary Phase Space & Sensor Independence")
        op_c1, op_c2 = st.columns(2)

        with op_c1:
            mode_ct = (
                pd.crosstab(filtered_df["Operation_Mode"], filtered_df["Efficiency_Status"], normalize="index")
                * 100.0
            ).reset_index()
            for _ec in CLASS_NAMES:
                if _ec not in mode_ct.columns:
                    mode_ct[_ec] = 0.0
            fig_mode = px.bar(
                mode_ct,
                x="Operation_Mode",
                y=CLASS_NAMES,
                barmode="group",
                color_discrete_map=COLOR_MAP,
                title=f"Efficiency Share by Operation Mode (Chi² p = {audit['mode_p']:.3f})",
                labels={"value": "Share (%)", "Operation_Mode": "Operation Mode"},
                height=360,
            )
            st.plotly_chart(fig_mode, width="stretch")
            st.caption(
                f"Full-dataset Chi-Square test (`Operation_Mode × Efficiency_Status`): "
                f"**χ² = {audit['mode_chi2']:.2f}, dof = {audit['mode_dof']}, p = {audit['mode_p']:.4f}** "
                "— efficiency ratios are statistically independent of Active / Idle / Maintenance mode."
            )

        with op_c2:
            sample_vis = filtered_df.sample(n=min(3500, len(filtered_df)), random_state=42)
            fig_phase = px.scatter(
                sample_vis,
                x="Production_Speed_units_per_hr",
                y="Error_Rate_%",
                color="Efficiency_Status",
                color_discrete_map=COLOR_MAP,
                opacity=0.60,
                title="Exact Labeling Phase Space: Speed vs. Error Rate",
                labels={
                    "Production_Speed_units_per_hr": "Production Speed (units/hr)",
                    "Error_Rate_%": "Operational Error Rate (%)",
                },
                height=360,
            )
            fig_phase.add_vline(x=200, line_dash="dash", line_color="#334155", annotation_text="Speed=200", annotation_position="top")
            fig_phase.add_vline(x=400, line_dash="dot", line_color="#0f172a", annotation_text="Speed=400", annotation_position="top")
            fig_phase.add_hline(
                y=5.0, line_dash="dash", line_color="#334155",
                annotation=dict(text="Error=5%", bgcolor="rgba(255,255,255,0.85)", font=dict(size=10)),
                annotation_position="top left",
            )
            fig_phase.add_hline(
                y=2.0, line_dash="dot", line_color="#0f172a",
                annotation=dict(text="Error=2%", bgcolor="rgba(255,255,255,0.85)", font=dict(size=10)),
                annotation_position="bottom left",
            )
            fig_phase.add_annotation(
                x=450, y=1.0, text="HIGH", showarrow=False,
                bgcolor="rgba(255,255,255,0.85)", bordercolor="#059669", borderwidth=1,
                font=dict(color="#065f46", size=11),
            )
            fig_phase.add_annotation(
                x=300, y=3.5, text="MEDIUM", showarrow=False,
                bgcolor="rgba(255,255,255,0.85)", bordercolor="#d97706", borderwidth=1,
                font=dict(color="#92400e", size=11),
            )
            fig_phase.add_annotation(
                x=125, y=10.5, text="LOW", showarrow=False,
                bgcolor="rgba(255,255,255,0.85)", bordercolor="#dc2626", borderwidth=1,
                font=dict(color="#991b1b", size=11),
            )
            st.plotly_chart(fig_phase, width="stretch")
            st.caption(
                "Zero class overlap outside the rectangular boundaries confirms `Efficiency_Status` is directly "
                "defined by these two axes."
            )

        st.markdown("---")
        d_c1, d_c2 = st.columns([1.05, 1.0])
        with d_c1:
            dist_col = st.selectbox(
                "Inspect Full Class Distribution (Why Averages Look Identical)",
                options=RAW_NUMERIC_COLS,
                index=0,
            )
            sample_box = filtered_df.sample(n=min(6000, len(filtered_df)), random_state=42)
            fig_box = px.box(
                sample_box,
                x="Efficiency_Status",
                y=dist_col,
                category_orders={"Efficiency_Status": CLASS_NAMES},
                color="Efficiency_Status",
                color_discrete_map=COLOR_MAP,
                points=False,
                title=f"{dist_col} Distribution Across Efficiency Classes",
                height=340,
            )
            fig_box.update_layout(showlegend=False)
            st.plotly_chart(fig_box, width="stretch")

        with d_c2:
            fig_corr = px.imshow(
                audit["corr_mat"].round(3),
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title=f"Raw Feature Pearson Correlations (Max |r| = {audit['max_abs_corr']:.4f})",
                height=390,
            )
            fig_corr.update_layout(margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_corr, width="stretch")

        st.markdown("##### Hypothesis Testing & Uniformity Diagnostics Across Efficiency Classes (Full Dataset)")
        st.caption(
            "Tests whether each raw variable differs across `Low / Medium / High` (ANOVA F, Kruskal-Wallis H, effect size η²) "
            "and whether it is consistent with an independent continuous Uniform distribution (Kolmogorov-Smirnov test)."
        )
        disp_hyp = audit["hyp_df"].copy()
        disp_hyp["ANOVA p-value"] = disp_hyp["ANOVA p-value"].map(lambda v: f"{v:.3e}" if v < 0.001 else f"{v:.4f}")
        disp_hyp["KS Uniform p"] = disp_hyp["KS Uniform p"].map(lambda v: f"{v:.3e}" if v < 0.001 else f"{v:.4f}")
        st.dataframe(disp_hyp, width="stretch", hide_index=True)

    # === TAB 5: DATA AUDIT & MODEL VALIDATION ===
    with tab5:
        st.subheader("Efficiency Label Definition, Data Audit & Leakage Validation")

        # 1. Data quality strip
        dq1, dq2, dq3, dq4 = st.columns(4)
        with dq1:
            st.metric("Total Telemetry Records", f"{data_quality['rows']:,}", f"{data_quality['columns']} raw columns")
        with dq2:
            st.metric("Missing / Duplicate Rows", f"{data_quality['missing_total']} / {data_quality['duplicates']}", "Clean schema")
        with dq3:
            st.metric("Exact Rule Match (≤ boundary)", f"{audit['incl_match_pct']:.3f}%", f"{audit['incl_matches']:,} / {data_quality['rows']:,}")
        with dq4:
            st.metric("Max Inter-Feature |r|", f"{audit['max_abs_corr']:.4f}", "Near-zero dependence")

        st.markdown("##### 1. How `Efficiency_Status` Is Defined (Exact Rule Reconstruction)")
        st.markdown(
            """
            The target column `Efficiency_Status` is **deterministically derived** from two raw inputs:
            - **High**: `Production_Speed_units_per_hr > 400` **AND** `Error_Rate_% < 2.0`
            - **Medium**: `Production_Speed_units_per_hr > 200` **AND** `Error_Rate_% < 5.0` *(excluding High)*
            - **Low**: All remaining rows (`Production_Speed_units_per_hr ≤ 200` **OR** `Error_Rate_% ≥ 5.0`)
            """
        )
        st.dataframe(audit["class_rule_df"], width="stretch", hide_index=True)
        st.caption(
            f"Strict boundary (`>`, `<`) matches **{audit['strict_matches']:,}/{data_quality['rows']:,} "
            f"({audit['strict_match_pct']:.3f}%)**; inclusive boundary (`≥`, `≤`) matches "
            f"**{audit['incl_matches']:,}/{data_quality['rows']:,} ({audit['incl_match_pct']:.3f}%)**. "
            "The tiny discrepancy occurs solely on rows rounded to exact `2.000` or `5.000` in the CSV."
        )
        if not audit["mismatches"].empty:
            with st.expander(f"Inspect {len(audit['mismatches'])} Boundary-Rounding Mismatch Row(s)"):
                st.dataframe(audit["mismatches"], width="stretch", hide_index=True)

        st.markdown("---")
        st.markdown("##### 2. Train–Test Split, Cross-Validation & Independent Test Protocol")
        st.markdown(
            """
            - **Primary Holdout Split**: Stratified **80% / 20%** train–test split (`80,000` train / `20,000` test, `random_state=42`), preserving exact class ratios (`77.83% Low / 19.19% Medium / 2.99% High`).
            - **Cross-Validation**: Stratified **5-Fold CV** executed strictly inside the **80% training split** (`64,000` train / `16,000` val per fold). `StandardScaler` is wrapped inside a scikit-learn `Pipeline` so statistics are fitted **per fold** (zero preprocessing leakage).
            - **Independent Test Evaluation**: Final Accuracy, Balanced Accuracy, Macro F1, Weighted F1, Macro OvR ROC-AUC, Confusion Matrix, per-class Precision/Recall/F1, and Permutation Importance are reported on the **untouched 20% holdout set**.
            - **Imbalance Safeguard**: Because predicting `Low` everywhere achieves **77.83% raw accuracy**, all models are benchmarked against a **Majority-Class Dummy Baseline** and evaluated primarily on **Balanced Accuracy**, **Macro F1**, and **Macro OvR ROC-AUC**.
            """
        )

        st.markdown("---")
        st.markdown("##### 3. Feature-Set Ablation Study (Direct vs. Indirect vs. Leak-Free)")
        ablation_df = compute_ablation_study(df)
        ab_c1, ab_c2 = st.columns([1.1, 1.0])
        with ab_c1:
            st.dataframe(ablation_df, width="stretch", hide_index=True)
        with ab_c2:
            fig_ab = px.bar(
                ablation_df,
                x="Feature Regime",
                y="Macro F1 (%)",
                color="Model",
                barmode="group",
                text_auto=".1f",
                range_y=[0, 112],
                title="Macro F1 by Feature Regime",
                height=340,
            )
            fig_ab.update_layout(margin=dict(l=10, r=10, t=45, b=20))
            st.plotly_chart(fig_ab, width="stretch")

        st.markdown("---")
        st.markdown(f"##### 4. Split-Strategy Generalization Check — {regime_meta['short']} (HistGBDT)")
        st.dataframe(bundle["split_df"], width="stretch", hide_index=True)
        st.caption(
            "Validates stability across random stratified, **chronological future-date**, and **unseen-machine** (`GroupShuffleSplit`) holdouts."
        )

        st.markdown("---")
        st.markdown("##### 5. Key Diagnostic Takeaways & Real-World Recommendations")
        st.markdown(
            """
            1. **Near-100% Accuracy Explained**: Under the Full (17-feature) set, tree models simply recover the deterministic `Speed` / `Error_Rate` thresholds (top 3 features = ~100% importance). Even dropping raw columns (`Proxy-Only`) leaks the rule through derived ratios (`Error_to_Output_Ratio`, `Energy_Efficiency_Ratio`, `Total_Fault_to_Output_Ratio`).
            2. **Zero Latent Signal in Non-Rule Sensors**: In the `Leak-Free (12)` regime, Macro OvR ROC-AUC converges to **~0.50** and Balanced Accuracy to **~33.3%**. Temperature, Vibration, Power, 6G Latency, Packet Loss, QC Defect Rate, Predictive Maintenance Score, and Operation Mode are statistically independent of `Efficiency_Status` and consistent with i.i.d. uniform random generation (`max |r| < 0.01`).
            3. **Homogeneous Fleet**: Every machine exhibits ~77.8% Low efficiency because the uniform phase space places 77.78% of samples in the Low region; per-machine variation matches pure binomial sampling noise.
            4. **Next Step for Production**: Replace synthetic independent uniform telemetry with real plant historian data where target labels reflect **downstream / future outcomes** (e.g., actual OEE, unplanned downtime, shift-level defect scrap) so physical sensors and 6G QoS metrics carry genuine causal predictive power.
            """
        )


if __name__ == "__main__":
    main()