"""
sql_queries.py
--------------
Sentencias SQL requeridas por la prueba técnica.

Se asume que la tabla en base de datos se llama `deudores`
y sus columnas corresponden 1:1 con las del archivo PruebaDS.xlsx.

Dialecto: SQL estándar (compatible con PostgreSQL, Vertica, Teradata, BigQuery).
Para ejecución local con pandasql (SQLite), reemplazar FETCH FIRST n ROWS ONLY por LIMIT n.
"""

# ---------------------------------------------------------------------------
# Query 4: Top 10 clientes con mayor saldo capital
# ---------------------------------------------------------------------------



# Versión SQLite / pandasql
QUERY_TOP10_SALDO = """
SELECT
    identificacion,
    tipo_documento,
    MAX(saldo_capital)  AS saldo_capital_maximo,
    COUNT(*)            AS meses_registrados,
    MAX(dias_mora)      AS dias_mora_maximo,
    MAX(departamento)   AS departamento
FROM deudores
GROUP BY identificacion, tipo_documento
ORDER BY saldo_capital_maximo DESC
LIMIT 10;
"""


# ---------------------------------------------------------------------------
# Query 5: Promedio de clientes que realizaron pago por departamento
# ---------------------------------------------------------------------------

QUERY_PROMEDIO_PAGO_DEPARTAMENTO = """
WITH pagos_por_mes AS (
    SELECT
        departamento,
        mes,
        SUM(pago)  AS clientes_que_pagaron,
        COUNT(*)   AS total_clientes
    FROM deudores
    WHERE departamento IS NOT NULL
    GROUP BY departamento, mes
)
SELECT
    departamento,
    COUNT(DISTINCT mes)                                        AS meses_registrados,
    ROUND(AVG(clientes_que_pagaron), 2)                       AS promedio_clientes_que_pagaron_por_mes,
    ROUND(AVG(total_clientes), 0)                             AS promedio_clientes_total_por_mes,
    ROUND(AVG(CAST(clientes_que_pagaron AS FLOAT)
              / NULLIF(total_clientes, 0)) * 100, 2)          AS tasa_pago_promedio_pct
FROM pagos_por_mes
GROUP BY departamento
ORDER BY promedio_clientes_que_pagaron_por_mes DESC;
"""


# ---------------------------------------------------------------------------
# Ejecución local
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import os
    import pandas as pd
    import pandasql as ps

    DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "PruebaDS.xlsx")
    deudores = pd.read_excel(DATA_PATH, dtype={"identificacion": str})

    print("=" * 60)
    print("QUERY 4 — Top 10 clientes con mayor saldo capital")
    print("=" * 60)
    resultado_q4 = ps.sqldf(QUERY_TOP10_SALDO, locals())
    print(resultado_q4.to_string(index=False))
    
    # Exportar Query 4 a CSV
    output_path_q4 = os.path.join(os.path.dirname(__file__), "..", "outputs", "resultado_top10_saldo.csv")
    resultado_q4.to_csv(output_path_q4, index=False, encoding='utf-8-sig')
    print(f"\n[INFO] Resultado Query 4 exportado exitosamente en: {output_path_q4}")

    print("\n" + "=" * 60)
    print("QUERY 5 — Promedio de clientes que pagaron por departamento")
    print("=" * 60)
    resultado_q5 = ps.sqldf(QUERY_PROMEDIO_PAGO_DEPARTAMENTO, locals())
    print(resultado_q5.to_string(index=False))
    
    # Exportar Query 5 a CSV
    output_path_q5 = os.path.join(os.path.dirname(__file__), "..", "data", "resultado_promedio_pago_departamento.csv")
    resultado_q5.to_csv(output_path_q5, index=False, encoding='utf-8-sig')
    print(f"\n[INFO] Resultado Query 5 exportado exitosamente en: {output_path_q5}")
