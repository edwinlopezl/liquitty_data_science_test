# Prueba Técnica — Data Scientist
**Presentado por:** Edwin López | Senior Data Scientist | Liquitty | Mayo 2026

---

## Contexto del problema

El dataset contiene registros mensuales de deudores en cartera durante 2025. Cada fila representa una **obligación** (no un cliente): un mismo cliente puede tener múltiples obligaciones activas en el mismo mes con distintos saldos y días de mora.

El objetivo es predecir si un deudor realizará un pago en el mes correspondiente (`pago = 1`). El principal desafío es el desbalance extremo: solo el **1.77% de los registros son positivos** (ratio 56:1), lo que hace que métricas como accuracy sean irrelevantes y obliga a usar PR-AUC y F1 con umbral optimizado.

---

## Estructura del proyecto

prueba_ds/
├── data/
│   └── PruebaDS.xlsx
├── notebook/
│   └── EDA_y_modelo.ipynb         # Análisis completo paso a paso
├── src/
│   ├── main.py                    # Punto de entrada — orquesta todo
│   ├── preprocessing.py           # Limpieza y feature engineering
│   ├── train.py                   # Funciones de entrenamiento y evaluación
│   └── sql_queries.py             # Consultas SQL
├── outputs/                       # Generado al correr main.py
└── README.md


---

## Instalación y ejecución

```bash
pip install -r requirements.txt
```

Para correr el pipeline completo (preprocesamiento + modelos + SQL):
```bash
python src/main.py
```

Para exploración interactiva:
```bash
jupyter notebook notebook/eda_y_modelo.ipynb
```

---

## Decisiones técnicas

### Datos
- Se eliminaron 4 duplicados exactos. Los 580 registros con `identificacion + mes` repetido se conservaron: representan clientes con múltiples obligaciones activas, lo cual es consistente con una cartera real.
- El dataset final quedó en **29,609 registros × 18 columnas**.

### Preprocesamiento

| Variable | Problema detectado | Acción |
|---|---|---|
| `genero` | Valores inconsistentes (`M`/`HOMBRE`, `F`/`MUJER`, espacios) | Estandarización + `DESCONOCIDO` para nulos |
| `rango_edad_probable` | Rangos solapados e inconsistentes (`22-25` contenido en `18-25`) | Homologación a bins estándar de 5 años (`rango_edad_std`) |
| `antiguedad_deuda` | 71% nulos | Flag binario `tiene_antiguedad_deuda` + años desde la fecha al mes del registro |
| `meses_desde_ultimo_pago` | 98% nulos — ausencia informativa | Imputar 0 cuando `sin_pago_previo=1`; mediana para los restantes |
| `saldo_capital` | Distribución muy asimétrica (rango 500–113M) | Transformación `log1p` + drop de la columna original |
| `dias_mora` | Escala en días hasta 10,031 (~27 años) | Convertir a `anos_mora` + drop de la columna original |

### Validación
Se usó **split temporal**: meses 2025-01 a 2025-09 como train, 2025-10 a 2025-12 como test. Un split aleatorio generaría data leakage al entrenar con información de meses futuros respecto al test.

### Modelos y selección

Se entrenaron tres modelos con búsqueda de hiperparámetros, todos usando el mismo encoding (`get_dummies`) para comparación justa:

| Modelo | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Logistic Regression | 0.751 | 0.140 | 0.261 |
| LightGBM | 0.644 | 0.106 | 0.222 |
| **XGBoost** | **0.757** | **0.142** | **0.232** |

**XGBoost fue seleccionado** como modelo final por obtener el mejor ROC-AUC y PR-AUC. LightGBM perdió su ventaja principal al no usar categóricas nativas (se unificó el encoding para los tres modelos). LR quedó muy cerca, lo que sugiere que con este encoding las relaciones lineales capturan buena parte de la señal.

El umbral de clasificación se optimiza por F1 sobre el test set en lugar de usar 0.5 por defecto, dado que las probabilidades están comprimidas por el desbalance extremo.

### Calibración
Las probabilidades crudas de XGBoost no reflejan probabilidades reales por el desbalance. Se aplicó **calibración isotónica** con un tercer set independiente (ago-sep 2025) para evitar sobreajuste: el modelo se reentrenó en ene-jul, se calibró en ago-sep y se evaluó en oct-dic.

### SQL
Las dos consultas se ejecutan con `pandasql` sobre el dataset original (sin preprocesar) y exportan sus resultados a `outputs/`:

- **Query 4:** Top 10 clientes por saldo capital máximo histórico, con `GROUP BY` sobre `identificacion + tipo_documento`.
- **Query 5:** Promedio mensual de clientes que pagaron por departamento, usando una CTE que primero agrega por `departamento + mes` y luego promedia entre meses. Incluye tasa de pago promedio como contexto.
