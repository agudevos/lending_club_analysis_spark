"""
01_perfil.py
Perfil del CSV ORIGINAL de préstamos aprobados de Lending Club (antes de limpiar).

Genera la evidencia que justifica cada regla de 02_limpieza.py:
  - nulos, % de nulos, distintos aproximados por columna
  - cuántos valores NO numéricos hay en cada columna (cast ingenuo a double)
  - min / max (numérico si la columna es numérica, lexicográfico si es texto)
  - top 5 valores de las columnas de cardinalidad baja/media
  - distribución completa de loan_status, filas basura (id no numérico)
  - porcentaje de préstamos terminados por año de emisión (censura temporal)

Todo se lee como texto (StringType): en el perfil no queremos que Spark
convierta nada por su cuenta, queremos ver el dato tal cual viene.

Uso (desde la carpeta Semana 10):
    python 01_perfil.py                  -> local[*]
    python 01_perfil.py --cores 8        -> local[8]
    python 01_perfil.py --muestra 200000 -> solo las primeras N filas (prueba rápida)

Salidas en resultados/:
    perfil_columnas.csv, top_valores.csv, loan_status.csv,
    filas_basura.csv, terminados_por_anio.csv, perfil_resumen.json
"""
import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import argparse
import csv
import json
import time

from pyspark import StorageLevel
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType

BASE = os.path.dirname(os.path.abspath(__file__))
CSV_POR_DEFECTO = os.path.join(BASE, "data", "accepted_2007_to_2018q4.csv",
                               "accepted_2007_to_2018Q4.csv")
RESULTADOS = os.path.join(BASE, "resultados")

# Estados que consideramos "préstamo terminado" (ver informe, punto 2)
ESTADOS_TERMINADOS = [
    "Fully Paid", "Charged Off", "Default",
    "Does not meet the credit policy. Status:Fully Paid",
    "Does not meet the credit policy. Status:Charged Off",
]

# Columnas de texto libre o identificadores: no tiene sentido sacar su top
SIN_TOP = {"id", "member_id", "url", "desc", "emp_title", "title"}
MAX_DISTINTOS_TOP = 1000   # top 5 solo para columnas con <= 1000 distintos


def parse_args():
    p = argparse.ArgumentParser(description="Perfil del CSV de aprobados")
    p.add_argument("--cores", default="*", help="hilos de local[n] (por defecto *)")
    p.add_argument("--mem", default="8g", help="memoria del driver (por defecto 8g)")
    p.add_argument("--input", default=CSV_POR_DEFECTO, help="ruta del CSV")
    p.add_argument("--muestra", type=int, default=0, help="usar solo las primeras N filas")
    return p.parse_args()


def leer_cabecera(ruta):
    """Lee la primera línea para construir un esquema de texto con las 151 columnas."""
    with open(ruta, "r", encoding="utf-8") as f:
        return next(csv.reader([f.readline()]))


def escribir_csv(ruta, filas, cabecera):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecera)
        w.writerows(filas)


def main():
    args = parse_args()
    os.makedirs(RESULTADOS, exist_ok=True)
    t0 = time.time()

    spark = (SparkSession.builder
             .master(f"local[{args.cores}]")
             .appName("LendingClub-01-perfil")
             .config("spark.driver.memory", args.mem)
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    columnas = leer_cabecera(args.input)
    esquema_texto = StructType([StructField(c, StringType(), True) for c in columnas])

    # escape='"' porque el CSV usa comillas dobles duplicadas dentro de campos
    # entrecomillados (RFC 4180); el escape por defecto de Spark es la barra '\'.
    df = (spark.read
          .option("header", "true")
          .option("quote", '"')
          .option("escape", '"')
          .option("mode", "PERMISSIVE")
          .schema(esquema_texto)
          .csv(args.input))
    if args.muestra > 0:
        df = df.limit(args.muestra)
    df = df.persist(StorageLevel.MEMORY_AND_DISK)

    n_total = df.count()
    print(f"Filas leídas (sin cabecera): {n_total:,}  | columnas: {len(columnas)}")

    # ------------------------------------------------------------------
    # 1) Filas basura: id no numérico (líneas resumen "Total amount funded...")
    # ------------------------------------------------------------------
    es_basura = ~F.coalesce(F.col("id").rlike(r"^[0-9]+$"), F.lit(False))
    basura = df.filter(es_basura).select("id", "loan_amnt", "loan_status").collect()
    escribir_csv(os.path.join(RESULTADOS, "filas_basura.csv"),
                 [[r["id"], r["loan_amnt"], r["loan_status"]] for r in basura],
                 ["id", "loan_amnt", "loan_status"])
    print(f"Filas basura (id no numérico): {len(basura)}")
    datos = df.filter(~es_basura)
    n_datos = n_total - len(basura)

    # ------------------------------------------------------------------
    # 2) Perfil por columna en UNA sola pasada de agregación
    #    nulos, distintos aproximados, no numéricos, min/max numérico y texto
    # ------------------------------------------------------------------
    aggs = []
    for c in columnas:
        col = F.col(c)
        num = col.try_cast("double")   # try_cast: null si no convierte (ANSI-safe)
        aggs += [
            F.count(col).alias(f"{c}__nonnull"),
            F.approx_count_distinct(col).alias(f"{c}__dist"),
            F.count(num).alias(f"{c}__num"),
            F.min(num).alias(f"{c}__minnum"),
            F.max(num).alias(f"{c}__maxnum"),
            F.min(col).alias(f"{c}__mintxt"),
            F.max(col).alias(f"{c}__maxtxt"),
        ]
    fila = datos.agg(*aggs).collect()[0].asDict()

    perfil = []
    for c in columnas:
        nonnull = fila[f"{c}__nonnull"]
        num_ok = fila[f"{c}__num"]
        es_numerica = nonnull > 0 and num_ok == nonnull
        perfil.append({
            "columna": c,
            "no_nulos": nonnull,
            "nulos": n_datos - nonnull,
            "pct_nulos": round(100.0 * (n_datos - nonnull) / n_datos, 2) if n_datos else None,
            "distintos_aprox": fila[f"{c}__dist"],
            "valores_no_numericos": nonnull - num_ok,
            "tipo_observado": "numerica" if es_numerica else ("vacia" if nonnull == 0 else "texto"),
            "min": fila[f"{c}__minnum"] if es_numerica else fila[f"{c}__mintxt"],
            "max": fila[f"{c}__maxnum"] if es_numerica else fila[f"{c}__maxtxt"],
        })
    cab = list(perfil[0].keys())
    escribir_csv(os.path.join(RESULTADOS, "perfil_columnas.csv"),
                 [[p[k] for k in cab] for p in perfil], cab)
    print("Perfil por columna -> resultados/perfil_columnas.csv")

    # ------------------------------------------------------------------
    # 3) Top 5 valores de columnas con cardinalidad <= MAX_DISTINTOS_TOP
    # ------------------------------------------------------------------
    top_filas = []
    for p in perfil:
        c = p["columna"]
        if c in SIN_TOP or p["distintos_aprox"] > MAX_DISTINTOS_TOP or p["no_nulos"] == 0:
            continue
        top = (datos.groupBy(c).count()
               .orderBy(F.desc("count")).limit(5).collect())
        for rango, r in enumerate(top, 1):
            top_filas.append([c, rango, r[c], r["count"],
                              round(100.0 * r["count"] / n_datos, 2)])
    escribir_csv(os.path.join(RESULTADOS, "top_valores.csv"), top_filas,
                 ["columna", "rango", "valor", "n", "pct"])
    print("Top valores -> resultados/top_valores.csv")

    # ------------------------------------------------------------------
    # 4) Distribución completa de loan_status (incluye nulos de filas basura)
    # ------------------------------------------------------------------
    estados = df.groupBy("loan_status").count().orderBy(F.desc("count")).collect()
    escribir_csv(os.path.join(RESULTADOS, "loan_status.csv"),
                 [[r["loan_status"], r["count"],
                   "si" if r["loan_status"] in ESTADOS_TERMINADOS else "no"] for r in estados],
                 ["loan_status", "n", "terminado"])
    print("\nDistribución de loan_status:")
    for r in estados:
        print(f"  {str(r['loan_status']):55s} {r['count']:>10,}")

    # ------------------------------------------------------------------
    # 5) % de préstamos terminados por año de emisión (censura por la derecha)
    # ------------------------------------------------------------------
    anios = (datos
             .withColumn("anio", F.substring("issue_d", -4, 4))
             .groupBy("anio")
             .agg(F.count("*").alias("total"),
                  F.sum(F.col("loan_status").isin(ESTADOS_TERMINADOS).cast("int")).alias("terminados"))
             .orderBy("anio").collect())
    escribir_csv(os.path.join(RESULTADOS, "terminados_por_anio.csv"),
                 [[r["anio"], r["total"], r["terminados"],
                   round(100.0 * r["terminados"] / r["total"], 1)] for r in anios],
                 ["anio", "total", "terminados", "pct_terminados"])

    resumen = {
        "filas_leidas": n_total,
        "filas_basura": len(basura),
        "filas_datos": n_datos,
        "columnas": len(columnas),
        "columnas_100pct_nulas": [p["columna"] for p in perfil if p["no_nulos"] == 0],
        "columnas_constantes": [p["columna"] for p in perfil if p["distintos_aprox"] == 1],
        "columnas_mas_50pct_nulos": [p["columna"] for p in perfil
                                     if p["pct_nulos"] is not None and p["pct_nulos"] > 50],
        "segundos": round(time.time() - t0, 1),
    }
    with open(os.path.join(RESULTADOS, "perfil_resumen.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)
    print(json.dumps(resumen, indent=2, ensure_ascii=False))

    df.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
