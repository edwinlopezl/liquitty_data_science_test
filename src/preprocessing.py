"""
preprocessing.py
----------------
Limpieza, imputación y feature engineering para PruebaDS.
"""

import pandas as pd
import numpy as np


GENERO_MAP = {
    "HOMBRE": "HOMBRE", "M": "HOMBRE",
    "MUJER":  "MUJER",  "F": "MUJER",
    "NO APLICA": "DESCONOCIDO",
    " ": np.nan,
}

RANGO_MAP = {
    "18-25": "20-24",   "22-25": "20-24",
    "25-30": "25-29",   "26-29": "25-29",
    "30-33": "30-34",   "31-35": "30-34",
    "34-37": "35-39",   "36-40": "35-39",
    "38-41": "40-44",   "42-45": "40-44",
    "46-49": "45-49",   "46-50": "45-49",
    "50-53": "50-54",   "51-55": "50-54",
    "54-57": "55-59",   "56-60": "55-59",
    "62-65": "60-64",
    "66-70": "65+",     "71-75": "65+",
    "Mas de 75": "65+", "66+":   "65+",
}

CAT_COLS = ["tipo_documento", "genero", "rango_edad_std", "departamento", "banco"]
TARGET   = "pago"


def cargar_datos(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, dtype={"identificacion": str})
    filas_antes = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    eliminados = filas_antes - len(df)
    if eliminados > 0:
        print(f"[cargar_datos] {eliminados} duplicados exactos eliminados — shape final: {df.shape}")
    return df


def preprocesar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Género
    df["genero"] = df["genero"].map(GENERO_MAP).fillna("DESCONOCIDO")

    # Rango edad
    df["rango_edad_std"] = (
        df["rango_edad_probable"]
        .map(RANGO_MAP)
        .fillna(df["rango_edad_probable"])
        .fillna("DESCONOCIDO")
    )
    df.drop(columns=["rango_edad_probable"], inplace=True)

    # Departamento
    df["departamento"] = df["departamento"].fillna("DESCONOCIDO")

    # Antigüedad deuda
    df["tiene_antiguedad_deuda"] = df["antiguedad_deuda"].notna().astype(int)
    ref = pd.to_datetime(df["mes"], format="%Y-%m") + pd.offsets.MonthBegin(1)
    df["anos_antiguedad_deuda"] = (
        (ref - df["antiguedad_deuda"]).dt.days / 365
    ).clip(lower=0).fillna(0).round(1)
    df.drop(columns=["antiguedad_deuda"], inplace=True)

    # Meses desde último pago
    mediana = df["meses_desde_ultimo_pago"].median()
    df["meses_desde_ultimo_pago"] = df.apply(
        lambda r: 0 if r["sin_pago_previo"] == 1
                  else (r["meses_desde_ultimo_pago"] if pd.notna(r["meses_desde_ultimo_pago"])
                        else mediana),
        axis=1,
    )

    # Saldo capital
    df["log_saldo_capital"] = np.log1p(df["saldo_capital"])
    df.drop(columns=["saldo_capital"], inplace=True)

    # Días mora
    df["anos_mora"] = (df["dias_mora"] / 365).round(1)
    df.drop(columns=["dias_mora"], inplace=True)

    # Encoding categóricas
    for col in CAT_COLS:
        df[col] = df[col].astype("category")

    return df


def obtener_X_y(df: pd.DataFrame):
    drop_cols = ["mes", "identificacion", TARGET]
    X = df[[c for c in df.columns if c not in drop_cols]]
    y = df[TARGET]
    return X, y
