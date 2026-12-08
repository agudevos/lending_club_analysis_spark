"""
03_fuga.py
Prueba de fuga de información sobre el Parquet limpio (data/loans_clean.parquet).

Idea: ninguna variable conocida en el momento de la solicitud debería separar por sí
sola los impagos de forma casi perfecta. Para cada variable se calcula el AUC que
consigue ELLA SOLA, con la MISMA partición que el experimento B de 04_modelos.py
(aleatoria 80/20, seed 42, misma lectura y mismo orden de columnas): se mide en train
y en test.
  - numéricas: el propio valor se usa como puntuación (AUC directo).
  - categóricas: cada categoría se sustituye por su tasa de impago calculada SOLO
    con train; las categorías nunca vistas en train reciben la tasa global de train.
  - Como una variable puede estar relacionada al revés con el impago, se informa
    max(AUC, 1 - AUC) en train y en test (también en las categóricas).
  - mths_since_recent_bc llega con nulos (la imputa el Pipeline de modelos): aquí se
    rellena con la mediana del train de la propia prueba.
Cualquier variable con AUC simétrico > 0,75 (en train o en test) se marca como
SOSPECHOSA de fuga. Como referencia, una puntuación de riesgo real (sub_grade /
int_rate) ronda AUC 0,67-0,68 con la etiqueta a 24 meses.

Control positivo (por defecto; se omite con --sin-control): lee del CSV original
algunas columnas que 02_limpieza.py eliminó por fuga (recoveries, last_fico_range_high,
total_rec_prncp...) y calcula su AUC sobre los préstamos terminados (Fully Paid frente
a Charged Off / Default), para demostrar que la prueba las habría detectado. Es igual
que en el notebook (a propósito con la etiqueta de terminados, sobre el CSV crudo).

Uso (desde la carpeta Semana 10):
    python 03_fuga.py                  -> local[*], con control positivo
    python 03_fuga.py --cores 8
    python 03_fuga.py --sin-control    -> sin el control positivo (no lee el CSV)
    python 03_fuga.py --muestra 0.03   -> sobre la muestra de 02_limpieza.py --muestra 0.03
                                          (data/loans_clean_muestra_0.03.parquet y resultados_muestra/)

Salidas: auc_por_variable.csv y auc_control_fuga.csv en resultados/ (o resultados_muestra/)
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
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType

BASE = os.path.dirname(os.path.abspath(__file__))
CSV_POR_DEFECTO = os.path.join(BASE, "data", "accepted_2007_to_2018q4.csv",
                               "accepted_2007_to_2018Q4.csv")
SEED = 42
UMBRAL_SOSPECHA = 0.75

# Columnas con fuga que 02_limpieza.py eliminó (para el control positivo)
CONTROL_FUGA = ["recoveries", "collection_recovery_fee", "total_rec_prncp", "total_pymnt",
                "last_pymnt_amnt", "last_fico_range_high", "out_prncp", "total_rec_late_fee"]
CONTROL_FUGA_CAT = ["debt_settlement_flag", "hardship_flag"]


def parse_args():
    p = argparse.ArgumentParser(description="Prueba de fuga: AUC por variable individual")
    p.add_argument("--cores", default="*", help="hilos de local[n] (por defecto *)")
    p.add_argument("--mem", default="10g", help="memoria del driver (por defecto 10g, como el notebook)")
    p.add_argument("--input", default=None, help="Parquet limpio (por defecto el que escribe 02_limpieza.py)")
    p.add_argument("--resultados", default=None,
                   help="carpeta de resultados (por defecto resultados/, o resultados_muestra/ con --muestra)")
    p.add_argument("--muestra", type=float, default=None,
                   help="la misma --muestra usada en 02_limpieza.py (usa su Parquet y resultados_muestra/)")
    p.add_argument("--csv", default=CSV_POR_DEFECTO, help="CSV original (control positivo)")
    p.add_argument("--sin-control", action="store_true", help="omitir el control positivo")
    p.add_argument("--control", action="store_true",
                   help="(compatibilidad) el control positivo ya se hace por defecto")
    return p.parse_args()


def escribir_csv(ruta, filas, cabecera):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecera)
        w.writerows(filas)


def etiqueta_muestra(m):
    return f"{m:g}" if m < 1 else str(int(m))


def auc(df, columna_score, evaluador):
    """AUC de una columna numérica usada directamente como puntuación."""
    d = df.select(F.col(columna_score).cast("double").alias("score"), F.col("label").cast("double"))
    return evaluador.evaluate(d)


def auc_categorica(train, evaluar, col, evaluador, tasa_global):
    """Codifica la categoría con su tasa de impago en train y mide el AUC en 'evaluar'."""
    tasas = train.groupBy(col).agg(F.avg("label").alias("tasa_cat"))
    d = (evaluar.join(F.broadcast(tasas), on=col, how="left")
                .select(F.coalesce("tasa_cat", F.lit(tasa_global)).alias("score"),
                        F.col("label").cast("double")))
    return evaluador.evaluate(d)


def main():
    args = parse_args()
    if args.muestra is None:
        parquet = args.input or os.path.join(BASE, "data", "loans_clean.parquet")
        resultados = args.resultados or os.path.join(BASE, "resultados")
    else:
        parquet = args.input or os.path.join(BASE, "data", f"loans_clean_muestra_{etiqueta_muestra(args.muestra)}.parquet")
        resultados = args.resultados or os.path.join(BASE, "resultados_muestra")
    assert os.path.exists(parquet), f"No existe {parquet}: ejecuta antes 02_limpieza.py (con la misma --muestra)"
    os.makedirs(resultados, exist_ok=True)
    t0 = time.time()

    spark = (SparkSession.builder
             .master(f"local[{args.cores}]")
             .appName("LendingClub-03-fuga")
             .config("spark.driver.memory", args.mem)
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.log.level", "ERROR")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    with open(os.path.join(resultados, "columnas_finales.json"), encoding="utf-8") as f:
        meta = json.load(f)
    categoricas, numericas = meta["categoricas"], meta["numericas"]
    imputar = [c for c in meta.get("nulos_permitidos", ["mths_since_recent_bc"]) if c in numericas]

    # Misma lectura que 04_modelos.py (mismas columnas y orden): randomSplit con la misma
    # semilla produce exactamente la partición del experimento B
    datos = (spark.read.parquet(parquet).select("id", "issue_year", "label", *categoricas, *numericas)
             .withColumn("label", F.col("label").cast("double")))
    train, test = datos.randomSplit([0.8, 0.2], seed=SEED)
    mediana = {c: train.approxQuantile(c, [0.5], 0.001)[0] for c in imputar}   # solo con train
    train = train.fillna(mediana).persist(StorageLevel.MEMORY_AND_DISK)
    test = test.fillna(mediana).persist(StorageLevel.MEMORY_AND_DISK)
    n_train, n_test = train.count(), test.count()
    tasa_global_train = train.agg(F.avg("label")).collect()[0][0]
    print(f"Partición del experimento B (aleatoria 80/20, seed {SEED}): train {n_train:,} | test {n_test:,} | "
          f"mediana de train para imputar: {mediana}")

    evaluador = BinaryClassificationEvaluator(rawPredictionCol="score", labelCol="label",
                                              metricName="areaUnderROC")
    filas = []
    # Columnas: auc = AUC en train sin simetrizar; auc_simetrico = max(AUC, 1 - AUC) en train;
    # auc_simetrico_test = lo mismo en test
    for c in numericas:
        a_tr, a_te = auc(train, c, evaluador), auc(test, c, evaluador)
        a_tr_s, a_te_s = max(a_tr, 1 - a_tr), max(a_te, 1 - a_te)
        filas.append([c, "numerica", round(a_tr, 4), round(a_tr_s, 4), round(a_te_s, 4),
                      "+" if a_tr >= 0.5 else "-",
                      "SOSPECHOSA" if max(a_tr_s, a_te_s) > UMBRAL_SOSPECHA else "ok"])
    for c in categoricas:
        a_tr = auc_categorica(train, train, c, evaluador, tasa_global_train)
        a_te = auc_categorica(train, test, c, evaluador, tasa_global_train)
        a_tr_s, a_te_s = max(a_tr, 1 - a_tr), max(a_te, 1 - a_te)
        filas.append([c, "categorica", round(a_tr, 4), round(a_tr_s, 4), round(a_te_s, 4),
                      "+" if a_te >= 0.5 else "-",
                      "SOSPECHOSA" if max(a_tr_s, a_te_s) > UMBRAL_SOSPECHA else "ok"])

    filas.sort(key=lambda f: -f[3])
    cab = ["variable", "tipo", "auc", "auc_simetrico", "auc_simetrico_test", "sentido", "estado"]
    escribir_csv(os.path.join(resultados, "auc_por_variable.csv"), filas, cab)
    train.unpersist()
    test.unpersist()

    print(f"\nAUC por variable individual (umbral de sospecha {UMBRAL_SOSPECHA}):")
    print(f"  {'variable':28s} {'tipo':10s} {'AUC train':>9s} {'AUC test':>9s}  estado")
    for f in filas:
        print(f"  {f[0]:28s} {f[1]:10s} {f[3]:9.4f} {f[4]:9.4f}  {f[6]}")
    sospechosas = [f[0] for f in filas if f[6] == "SOSPECHOSA"]
    print(f"\nVariables sospechosas de fuga: {sospechosas if sospechosas else 'ninguna'}")

    # ------------------------------------------------------------------
    # Control positivo: las columnas de fuga eliminadas SÍ deberían marcarse
    # (misma lectura y misma muestra del CSV que en el notebook y en 02_limpieza.py)
    # ------------------------------------------------------------------
    if not args.sin_control:
        with open(args.csv, "r", encoding="utf-8") as f:
            cabecera = next(csv.reader([f.readline()]))
        esquema = StructType([StructField(c, StringType(), True) for c in cabecera])
        crudo = (spark.read.option("header", "true").option("quote", '"').option("escape", '"')
                 .option("mode", "PERMISSIVE").schema(esquema).csv(args.csv))
        if args.muestra is not None and args.muestra < 1:
            crudo = crudo.sample(fraction=args.muestra, seed=SEED)
        elif args.muestra is not None:
            crudo = crudo.limit(int(args.muestra))
        crudo = (crudo.filter(F.col("loan_status").isin("Fully Paid", "Charged Off", "Default"))
                 .select(F.when(F.col("loan_status") == "Fully Paid", 0).otherwise(1).alias("label"),
                         *[F.col(c).try_cast("double").alias(c) for c in CONTROL_FUGA],
                         *[F.col(c) for c in CONTROL_FUGA_CAT])
                 .persist(StorageLevel.MEMORY_AND_DISK))
        filas_c = []
        for c in CONTROL_FUGA:
            a = auc(crudo.filter(F.col(c).isNotNull()), c, evaluador)
            filas_c.append([c, round(max(a, 1 - a), 4),
                            "SOSPECHOSA" if max(a, 1 - a) > UMBRAL_SOSPECHA else "ok"])
        for c in CONTROL_FUGA_CAT:
            a = auc(crudo.withColumn(c, (F.col(c) == "Y").cast("double")), c, evaluador)
            filas_c.append([c, round(max(a, 1 - a), 4),
                            "SOSPECHOSA" if max(a, 1 - a) > UMBRAL_SOSPECHA else "ok"])
        crudo.unpersist()
        filas_c.sort(key=lambda f: -f[1])
        escribir_csv(os.path.join(resultados, "auc_control_fuga.csv"), filas_c,
                     ["variable_eliminada", "auc_simetrico", "estado"])
        print("\nControl positivo (columnas eliminadas por fuga):")
        for f in filas_c:
            print(f"  {f[0]:28s} {f[1]:7.4f}  {f[2]}")

    print(f"\nTiempo total: {time.time() - t0:.1f} s. Resultados en {resultados}")
    spark.stop()


if __name__ == "__main__":
    main()
