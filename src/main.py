"""
main.py
-------
Punto de entrada del proyecto. Orquesta carga, preprocesamiento,
entrenamiento, evaluación y consultas SQL.

Uso:
    python src/main.py
"""

import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

from preprocessing import cargar_datos, preprocesar
from train import (
    preparar_sets,
    entrenar_logistic_regression,
    entrenar_lightgbm,
    entrenar_xgboost,
    comparar_modelos,
    calibrar_y_guardar,
)
from sql_queries import QUERY_TOP10_SALDO, QUERY_PROMEDIO_PAGO_DEPARTAMENTO

import pandas as pd
import pandasql as ps

DATA_PATH  = os.path.join(os.path.dirname(__file__), "..", "data", "PruebaDS.xlsx")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def paso_carga():
    print("\n[1/5] Cargando y preprocesando datos...")
    df = preprocesar(cargar_datos(DATA_PATH))
    print(f"Shape: {df.shape} | Nulos: {df.isnull().sum().sum()}")
    return df


def paso_entrenamiento(df):
    print("\n[2/5] Preparando sets...")
    X_train, X_test, y_train, y_test, spw, feature_cols, train_meses = preparar_sets(df, OUTPUT_DIR)

    print("\n[3/5] Entrenando modelos...")
    prob_lr,  res_lr                       = entrenar_logistic_regression(X_train, X_test, y_train, y_test, OUTPUT_DIR)
    prob_lgb, res_lgb                      = entrenar_lightgbm(X_train, X_test, y_train, y_test, spw, OUTPUT_DIR)
    prob_xgb, res_xgb, mejor_xgb, X_test_xgb = entrenar_xgboost(X_train, X_test, y_train, y_test, spw, OUTPUT_DIR)

    print("\n[4/5] Comparando modelos...")
    comparar_modelos(res_lr, res_lgb, res_xgb, prob_lr, prob_lgb, prob_xgb, y_test, OUTPUT_DIR)

    calibrar_y_guardar(DATA_PATH, mejor_xgb, X_train, X_test_xgb, feature_cols,
                       spw, y_test, prob_xgb, res_xgb, train_meses, OUTPUT_DIR)


def paso_sql():
    print("\n[5/5] Ejecutando consultas SQL...")
    deudores = cargar_datos(DATA_PATH)

    print("\n" + "=" * 60)
    print("QUERY 4 — Top 10 clientes con mayor saldo capital")
    print("=" * 60)
    resultado_q4 = ps.sqldf(QUERY_TOP10_SALDO, locals())
    print(resultado_q4.to_string(index=False))
    resultado_q4.to_csv(os.path.join(OUTPUT_DIR, "resultado_top10_saldo.csv"),
                        index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print("QUERY 5 — Promedio de clientes que pagaron por departamento")
    print("=" * 60)
    resultado_q5 = ps.sqldf(QUERY_PROMEDIO_PAGO_DEPARTAMENTO, locals())
    print(resultado_q5.to_string(index=False))
    resultado_q5.to_csv(os.path.join(OUTPUT_DIR, "resultado_promedio_pago_departamento.csv"),
                        index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    df = paso_carga()
    paso_entrenamiento(df)
    paso_sql()
