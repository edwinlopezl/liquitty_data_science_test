"""
train.py
--------
Funciones de entrenamiento, evaluación y calibración.
Orquestadas desde main.py.
"""

import os
import sys
import pickle

sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, classification_report,
    roc_curve, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay,
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, ParameterGrid
import lightgbm as lgb
from xgboost import XGBClassifier

from preprocessing import cargar_datos, preprocesar, TARGET

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.dpi"] = 110


# ─────────────────────────────────────────────────────────────────────────────
# SPLIT Y ENCODING
# ─────────────────────────────────────────────────────────────────────────────

def preparar_sets(df, output_dir):
    DROP = ["mes", "identificacion", TARGET]
    TRAIN_MESES = [f"2025-{m:02d}" for m in range(1, 10)]
    TEST_MESES  = [f"2025-{m:02d}" for m in range(10, 13)]

    df_train = df[df["mes"].isin(TRAIN_MESES)].copy()
    df_test  = df[df["mes"].isin(TEST_MESES)].copy()

    feature_cols = [c for c in df.columns if c not in DROP]

    X_train = pd.get_dummies(df_train[feature_cols], drop_first=True)
    X_test  = pd.get_dummies(df_test[feature_cols],  drop_first=True)
    X_test  = X_test.reindex(columns=X_train.columns, fill_value=0)

    y_train = df_train[TARGET]
    y_test  = df_test[TARGET]

    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    spw = neg / pos

    print(f"Train: {len(df_train):,} filas | positivos: {y_train.sum()} ({y_train.mean()*100:.2f}%)")
    print(f"Test:  {len(df_test):,} filas  | positivos: {y_test.sum()} ({y_test.mean()*100:.2f}%)")
    print(f"scale_pos_weight: {spw:.1f}")
    print(f"Features tras dummies: {X_train.shape[1]}")

    return X_train, X_test, y_train, y_test, spw, feature_cols, TRAIN_MESES


# ─────────────────────────────────────────────────────────────────────────────
# FUNCIONES DE EVALUACIÓN
# ─────────────────────────────────────────────────────────────────────────────

def buscar_umbral_optimo(y_true, y_prob):
    umbrales = np.unique(np.percentile(y_prob, np.arange(50, 100, 0.5)))
    mejor_score, mejor_umbral = 0, 0.5
    for u in umbrales:
        pred = (y_prob >= u).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > mejor_score:
            mejor_score = score
            mejor_umbral = u
    return mejor_umbral, mejor_score


def plot_evaluacion(nombre, y_true, y_prob, output_dir, umbral=None):
    if umbral is None:
        umbral, _ = buscar_umbral_optimo(y_true, y_prob)
    y_pred = (y_prob >= umbral).astype(int)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    fig.suptitle(nombre, fontsize=12)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    axes[0,0].plot(fpr, tpr, color="#546e7a", linewidth=2, label=f"AUC = {auc:.3f}")
    axes[0,0].plot([0,1], [0,1], "k--", linewidth=0.8)
    axes[0,0].set_xlabel("FPR"); axes[0,0].set_ylabel("TPR")
    axes[0,0].set_title("ROC")
    axes[0,0].legend(fontsize=9)

    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    axes[0,1].plot(rec, prec, color="#546e7a", linewidth=2, label=f"AP = {ap:.3f}")
    axes[0,1].axhline(y_true.mean(), color="gray", linestyle="--", linewidth=0.8,
                      label=f"baseline = {y_true.mean():.3f}")
    axes[0,1].set_xlabel("Recall"); axes[0,1].set_ylabel("Precision")
    axes[0,1].set_title("Precision-Recall")
    axes[0,1].legend(fontsize=9)

    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm).plot(ax=axes[1,0], colorbar=False)
    axes[1,0].set_title(f"Confusion Matrix  (umbral={umbral:.3f})")

    orden     = np.argsort(y_prob)[::-1]
    y_sorted  = np.array(y_true)[orden]
    deciles   = np.array_split(y_sorted, 10)
    lift_vals = [d.mean() / y_true.mean() for d in deciles]
    axes[1,1].bar(range(1, 11), lift_vals, color="#78909c", edgecolor="white")
    axes[1,1].axhline(1, color="black", linestyle="--", linewidth=0.8)
    axes[1,1].set_xlabel("Decil"); axes[1,1].set_ylabel("Lift")
    axes[1,1].set_title("Lift por decil")
    axes[1,1].set_xticks(range(1, 11))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"evaluacion_{nombre.replace(' ', '_')}.png"), dpi=150)
    plt.close()

    print(f"ROC-AUC : {auc:.4f}")
    print(f"PR-AUC  : {ap:.4f}")
    print(f"F1      : {f1_score(y_true, y_pred, zero_division=0):.4f}  (umbral={umbral:.4f})")
    print()
    print(classification_report(y_true, y_pred, zero_division=0))

    return {"nombre": nombre, "roc_auc": auc, "pr_auc": ap,
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "umbral": umbral}


def plot_importancia_shap(nombre, model, X, output_dir, top_n=20):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"Importancia de variables — {nombre}", fontsize=11)

    imp = (
        pd.DataFrame({"feature": X.columns, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )
    axes[0].barh(imp["feature"][::-1], imp["importance"][::-1], color="#78909c")
    axes[0].set_title(f"Top {top_n} — Importance (split)")
    axes[0].set_xlabel("Importance")

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    plt.sca(axes[1])
    shap.summary_plot(shap_values, X, max_display=top_n, show=False, plot_size=None)
    axes[1].set_title("SHAP summary")

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"shap_{nombre.replace(' ', '_')}.png"),
                dpi=150, bbox_inches="tight")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# MODELOS
# ─────────────────────────────────────────────────────────────────────────────

def entrenar_logistic_regression(X_train, X_test, y_train, y_test, output_dir):
    print("\n--- Logistic Regression ---")

    X_train_lr = pd.get_dummies(X_train, drop_first=True)
    X_test_lr  = pd.get_dummies(X_test,  drop_first=True)
    X_test_lr  = X_test_lr.reindex(columns=X_train_lr.columns, fill_value=0)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    param_grid_lr = {
        "lr__C":       [0.01, 0.1, 1, 10],
        "lr__solver":  ["lbfgs", "saga"],
        "lr__penalty": ["l2"],
    }
    grid_lr = GridSearchCV(
        pipeline, param_grid_lr,
        scoring="average_precision",
        cv=5, n_jobs=-1, verbose=0,
    )
    grid_lr.fit(X_train_lr, y_train)

    print("Mejores parámetros:", grid_lr.best_params_)
    print(f"PR-AUC cv (train): {grid_lr.best_score_:.4f}")

    cv_results_lr = (
        pd.DataFrame(grid_lr.cv_results_)
        [["param_lr__C", "param_lr__solver", "mean_test_score", "std_test_score", "rank_test_score"]]
        .sort_values("rank_test_score")
        .rename(columns={
            "param_lr__C":      "C",
            "param_lr__solver": "solver",
            "mean_test_score":  "pr_auc_mean",
            "std_test_score":   "pr_auc_std",
            "rank_test_score":  "rank",
        })
    )
    print(cv_results_lr.to_string(index=False))

    prob_lr = grid_lr.best_estimator_.predict_proba(X_test_lr)[:, 1]
    res_lr  = plot_evaluacion("Logistic Regression", y_test, prob_lr, output_dir)
    return prob_lr, res_lr


def entrenar_lightgbm(X_train, X_test, y_train, y_test, spw, output_dir):
    print("\n--- LightGBM ---")

    param_grid_lgb = {
        "n_estimators":  [300, 500],
        "learning_rate": [0.03, 0.05],
        "num_leaves":    [31, 63],
        "reg_alpha":     [0.01, 0.1],
    }

    resultados_lgb = []
    for params in ParameterGrid(param_grid_lgb):
        model = lgb.LGBMClassifier(
            **params,
            scale_pos_weight=spw,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=5,
            reg_lambda=0.01,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_train, y_train,
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)],
            eval_set=[(X_test, y_test)],
            eval_metric="average_precision",
        )
        prob = model.predict_proba(X_test)[:, 1]
        ap   = average_precision_score(y_test, prob)
        resultados_lgb.append({**params, "pr_auc": ap, "model": model, "prob": prob})

    grid_df_lgb = (
        pd.DataFrame([{k: v for k, v in r.items() if k not in ("model", "prob")}
                      for r in resultados_lgb])
        .sort_values("pr_auc", ascending=False)
        .reset_index(drop=True)
    )
    print(grid_df_lgb.to_string(index=False))

    mejor_lgb = max(resultados_lgb, key=lambda r: r["pr_auc"])
    lgb_best  = mejor_lgb["model"]
    prob_lgb  = mejor_lgb["prob"]

    print("\nMejores parámetros:")
    for k, v in mejor_lgb.items():
        if k not in ("model", "prob"):
            print(f"  {k}: {v}")

    res_lgb = plot_evaluacion("LightGBM", y_test, prob_lgb, output_dir)
    plot_importancia_shap("LightGBM", lgb_best, X_test, output_dir)
    return prob_lgb, res_lgb


def entrenar_xgboost(X_train, X_test, y_train, y_test, spw, output_dir):
    print("\n--- XGBoost ---")

    X_train_xgb = pd.get_dummies(X_train, drop_first=True)
    X_test_xgb  = pd.get_dummies(X_test,  drop_first=True)
    X_test_xgb  = X_test_xgb.reindex(columns=X_train_xgb.columns, fill_value=0)

    param_grid_xgb = {
        "n_estimators":  [300, 500],
        "learning_rate": [0.03, 0.05],
        "max_depth":     [4, 6],
        "reg_alpha":     [0.01, 0.1],
    }

    resultados_xgb = []
    for params in ParameterGrid(param_grid_xgb):
        model = XGBClassifier(
            **params,
            scale_pos_weight=spw,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
            eval_metric="aucpr",
            early_stopping_rounds=50,
        )
        model.fit(
            X_train_xgb, y_train,
            eval_set=[(X_test_xgb, y_test)],
            verbose=False,
        )
        prob = model.predict_proba(X_test_xgb)[:, 1]
        ap   = average_precision_score(y_test, prob)
        resultados_xgb.append({**params, "pr_auc": ap, "model": model, "prob": prob})

    grid_df_xgb = (
        pd.DataFrame([{k: v for k, v in r.items() if k not in ("model", "prob")}
                      for r in resultados_xgb])
        .sort_values("pr_auc", ascending=False)
        .reset_index(drop=True)
    )
    print(grid_df_xgb.to_string(index=False))

    mejor_xgb = max(resultados_xgb, key=lambda r: r["pr_auc"])
    xgb_best  = mejor_xgb["model"]
    prob_xgb  = mejor_xgb["prob"]

    print("\nMejores parámetros:")
    for k, v in mejor_xgb.items():
        if k not in ("model", "prob"):
            print(f"  {k}: {v}")

    res_xgb = plot_evaluacion("XGBoost", y_test, prob_xgb, output_dir)
    plot_importancia_shap("XGBoost", xgb_best, X_test_xgb, output_dir)
    return prob_xgb, res_xgb, mejor_xgb, X_test_xgb


# ─────────────────────────────────────────────────────────────────────────────
# COMPARACIÓN
# ─────────────────────────────────────────────────────────────────────────────

def comparar_modelos(res_lr, res_lgb, res_xgb, prob_lr, prob_lgb, prob_xgb, y_test, output_dir):
    resumen = pd.DataFrame([res_lr, res_lgb, res_xgb]).set_index("nombre").round(4)
    print(resumen.to_string())
    resumen.to_csv(os.path.join(output_dir, "resumen_modelos.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for nombre, prob in [("Logistic Regression", prob_lr),
                         ("LightGBM",            prob_lgb),
                         ("XGBoost",             prob_xgb)]:
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = roc_auc_score(y_test, prob)
        axes[0].plot(fpr, tpr, linewidth=1.8, label=f"{nombre} ({auc:.3f})")
        prec, rec, _ = precision_recall_curve(y_test, prob)
        ap = average_precision_score(y_test, prob)
        axes[1].plot(rec, prec, linewidth=1.8, label=f"{nombre} ({ap:.3f})")

    axes[0].plot([0,1], [0,1], "k--", linewidth=0.8)
    axes[0].set_title("ROC — comparativa"); axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].legend(fontsize=9)
    axes[1].axhline(y_test.mean(), color="gray", linestyle="--", linewidth=0.8,
                    label=f"baseline = {y_test.mean():.3f}")
    axes[1].set_title("Precision-Recall — comparativa")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "comparativa_modelos.png"), dpi=150)
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# CALIBRACIÓN Y GUARDADO
# ─────────────────────────────────────────────────────────────────────────────

def calibrar_y_guardar(data_path, mejor_xgb, X_train, X_test_xgb, feature_cols,
                       spw, y_test, prob_xgb, res_xgb, train_meses, output_dir):
    print("Modelo final seleccionado: XGBoost")
    print(f"  ROC-AUC : {res_xgb['roc_auc']:.4f}")
    print(f"  PR-AUC  : {res_xgb['pr_auc']:.4f}")
    print(f"  F1      : {res_xgb['f1']:.4f}  (umbral={res_xgb['umbral']:.4f})")

    CALIB_MESES     = ["2025-08", "2025-09"]
    TRAIN_MESES_CAL = [m for m in train_meses if m not in CALIB_MESES]

    df_full      = preprocesar(cargar_datos(data_path))
    df_train_cal = df_full[df_full["mes"].isin(TRAIN_MESES_CAL)].copy()
    df_calib     = df_full[df_full["mes"].isin(CALIB_MESES)].copy()

    X_train_cal = pd.get_dummies(df_train_cal[feature_cols], drop_first=True).reindex(columns=X_train.columns, fill_value=0)
    X_calib     = pd.get_dummies(df_calib[feature_cols],     drop_first=True).reindex(columns=X_train.columns, fill_value=0)
    y_calib     = df_calib[TARGET]

    xgb_recal = XGBClassifier(
        **{k: v for k, v in mejor_xgb.items() if k not in ("model", "prob", "pr_auc")},
        scale_pos_weight=spw, subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbosity=0,
        eval_metric="aucpr", early_stopping_rounds=50,
    )
    xgb_recal.fit(
        X_train_cal, df_train_cal[TARGET],
        eval_set=[(X_calib, y_calib)], verbose=False,
    )

    calibrador = CalibratedClassifierCV(xgb_recal, method="isotonic", cv="prefit")
    calibrador.fit(X_calib, y_calib)
    prob_cal = calibrador.predict_proba(X_test_xgb)[:, 1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(prob_xgb, bins=40, color="#78909c", edgecolor="white", alpha=0.8, label="sin calibrar")
    axes[0].hist(prob_cal,  bins=40, color="#e57373", edgecolor="white", alpha=0.6, label="calibrado")
    axes[0].set_title("Distribución de probabilidades")
    axes[0].set_xlabel("Probabilidad predicha")
    axes[0].legend()

    fraction_pos_raw, mean_pred_raw = calibration_curve(y_test, prob_xgb, n_bins=10)
    fraction_pos_cal, mean_pred_cal = calibration_curve(y_test, prob_cal,  n_bins=10)
    axes[1].plot([0,1], [0,1], "k--", linewidth=0.8, label="calibración perfecta")
    axes[1].plot(mean_pred_raw, fraction_pos_raw, marker="o", color="#78909c", label="XGBoost sin calibrar")
    axes[1].plot(mean_pred_cal, fraction_pos_cal, marker="s", color="#e57373", label="XGBoost calibrado")
    axes[1].set_title("Reliability diagram")
    axes[1].set_xlabel("Probabilidad predicha promedio")
    axes[1].set_ylabel("Fracción de positivos reales")
    axes[1].legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "calibracion.png"), dpi=150)
    plt.close()

    umbral_cal, _ = buscar_umbral_optimo(y_test, prob_cal)
    print(f"\nPost-calibración:")
    print(f"  ROC-AUC : {roc_auc_score(y_test, prob_cal):.4f}")
    print(f"  PR-AUC  : {average_precision_score(y_test, prob_cal):.4f}")
    print(f"  F1      : {f1_score(y_test, (prob_cal >= umbral_cal).astype(int), zero_division=0):.4f}  (umbral={umbral_cal:.4f})")

    with open(os.path.join(output_dir, "modelo_final.pkl"), "wb") as f:
        pickle.dump({"model": calibrador, "umbral": umbral_cal}, f)

    print(f"\nGuardado en outputs/modelo_final.pkl")
