"""
04_modelos.py
Clasificación del impago a 24 meses con SparkML sobre el Parquet limpio
(data/loans_clean.parquet, que escribe 02_limpieza.py).

Experimentos (todos se guardan en resultados/):
  A. Modelos con parámetros por defecto, con y sin pesos de clase (weightCol),
     sobre una partición ALEATORIA 80/20 (seed 42) de todo el dataset limpio
     (la misma partición que la prueba de fuga de 03_fuga.py).
  B. Ajuste de hiperparámetros con TrainValidationSplit (con pesos) sobre el train
     aleatorio y reentrenamiento del mejor de cada modelo con todo el train.
  C. Robustez temporal con validación temporal: para cada combinación de la rejilla
     se entrena con 2012-2014 y se mide el AUC en 2015 (preparación y pesos ajustados
     con 2012-2014); con la mejor se reentrena todo con 2012-2015 y se evalúa una
     sola vez en 2016 (todos los elegibles, enero-noviembre).

Referencia (benchmark): la propia nota de riesgo de Lending Club (sub_grade A1..G5)
usada directamente como puntuación. Responde a "¿el modelo mejora la nota que ya
asignaba Lending Club?".

Modelos: LogisticRegression, DecisionTree, RandomForest y GBT.
Preparación de características (un Pipeline ajustado SOLO con el train de cada experimento):
  - Imputer(strategy="median") para mths_since_recent_bc (llega nula del Parquet).
  - StringIndexer para las categóricas (handleInvalid="keep" por si en test aparece
    una categoría nueva).
  - Árboles: VectorAssembler(índices + numéricas) con TODAS las features. Los índices
    llevan metadatos nominales, así que los árboles los tratan como categóricas
    (maxBins=64 > 51 estados).
  - Regresión logística (interpretable): sin grade (queda sub_grade), OneHotEncoder +
    VectorAssembler + StandardScaler, y regularización L2 (elasticNetParam = 0).

Métricas: AUC ROC (principal), AUC PR (importante con un 12,8 % de impagos), accuracy,
precisión/recall/F1 de la clase impago y matriz de confusión con umbral 0,5. El AUC se
calcula con la columna "probability" (en DecisionTree rawPrediction son recuentos y
daría un AUC erróneo). Las predicciones se cachean porque se recorren cuatro veces.

Uso (desde la carpeta Semana 10):
    python 04_modelos.py                      -> todo, local[*], driver 10g
    python 04_modelos.py --cores 8 --mem 10g
    python 04_modelos.py --muestra 0.03       -> sobre la muestra de 02_limpieza.py --muestra 0.03
                                                 (si no existe ese Parquet, muestrea el completo);
                                                 escribe en resultados_muestra/
    python 04_modelos.py --experimentos A     -> solo algunos experimentos (A, B, C)
    python 04_modelos.py --sin-tuning         -> sin ajuste: lee mejores_hiperparametros*.json

Salidas: metricas_modelos.csv, curvas_roc.csv, importancia_variables.csv,
tuning_validacion.csv, mejores_hiperparametros.json (B), mejores_hiperparametros_C.json,
particiones.json y tiempos_modelos.csv.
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
from pyspark.ml import Pipeline
from pyspark.ml.classification import (DecisionTreeClassifier, GBTClassifier,
                                       LogisticRegression, RandomForestClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BASE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
MAX_BINS = 64
ANIO_FIN_TRAIN = 2015          # experimento C: train 2012-2015, test 2016
MODELOS = ["LogisticRegression", "DecisionTree", "RandomForest", "GBT"]


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Modelos SparkML de impago a 24 meses (Lending Club)")
    p.add_argument("--cores", default="*", help="hilos de local[n] (por defecto *)")
    p.add_argument("--mem", default="10g", help="memoria del driver (por defecto 10g, como el notebook)")
    p.add_argument("--input", default=None, help="Parquet limpio (por defecto el que escribe 02_limpieza.py)")
    p.add_argument("--resultados", default=None,
                   help="carpeta de resultados (por defecto resultados/, o resultados_muestra/ con --muestra)")
    p.add_argument("--muestra", type=float, default=None,
                   help="la misma --muestra usada en 02_limpieza.py (usa su Parquet); si ese Parquet no "
                        "existe y es una fracción, muestrea el Parquet completo (prueba rápida)")
    p.add_argument("--frac-tuning", type=float, default=0.25,
                   help="fracción del train usada en el ajuste de RF y GBT (por defecto 0.25)")
    p.add_argument("--experimentos", default="ABC", help="experimentos a ejecutar (por defecto ABC)")
    p.add_argument("--sin-tuning", action="store_true",
                   help="no ajustar: usar mejores_hiperparametros.json y mejores_hiperparametros_C.json")
    return p.parse_args()


def escribir_csv(ruta, filas, cabecera):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecera)
        w.writerows(filas)


def etiqueta_muestra(m):
    return f"{m:g}" if m < 1 else str(int(m))


def con_pesos(df, tasa_impago):
    """Añade 'peso' para equilibrar las clases: cada clase suma el 50 % del peso total."""
    w1, w0 = 0.5 / tasa_impago, 0.5 / (1.0 - tasa_impago)
    return df.withColumn("peso", F.when(F.col("label") == 1, w1).otherwise(w0))


def preparacion(categoricas, numericas, categoricas_lr, imputar_en_pipeline):
    """Imputer (mediana del train) + StringIndexer + ensamblado para árboles (todas las
    features) y para la regresión logística (solo categoricas_lr en one-hot, escalado)."""
    imputar = [c for c in imputar_en_pipeline if c in numericas]
    imputer = Imputer(strategy="median", inputCols=imputar, outputCols=[c + "_imp" for c in imputar])
    num_vec = [c + "_imp" if c in imputar else c for c in numericas]
    idx = [c + "_idx" for c in categoricas]
    indexers = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in categoricas]
    arboles = VectorAssembler(inputCols=idx + num_vec, outputCol="f_arbol")
    ohe = OneHotEncoder(inputCols=[c + "_idx" for c in categoricas_lr],
                        outputCols=[c + "_ohe" for c in categoricas_lr], handleInvalid="keep")
    lr_vec = VectorAssembler(inputCols=[c + "_ohe" for c in categoricas_lr] + num_vec, outputCol="f_lr_raw")
    escalado = StandardScaler(inputCol="f_lr_raw", outputCol="f_lr", withMean=False, withStd=True)
    return Pipeline(stages=[imputer] + indexers + [arboles, ohe, lr_vec, escalado])


def crear_modelo(nombre, pesos):
    """Modelo con parámetros por defecto (salvo maxBins, las columnas y elasticNet = 0 en LR)."""
    comunes = dict(labelCol="label", seed=SEED) if nombre != "LogisticRegression" else dict(labelCol="label")
    if pesos:
        comunes["weightCol"] = "peso"
    if nombre == "LogisticRegression":
        return LogisticRegression(featuresCol="f_lr", elasticNetParam=0.0, **comunes)   # L2 (ridge) si regParam > 0
    if nombre == "DecisionTree":
        return DecisionTreeClassifier(featuresCol="f_arbol", maxBins=MAX_BINS, **comunes)
    if nombre == "RandomForest":
        return RandomForestClassifier(featuresCol="f_arbol", maxBins=MAX_BINS, **comunes)
    if nombre == "GBT":
        return GBTClassifier(featuresCol="f_arbol", maxBins=MAX_BINS, **comunes)
    raise ValueError(nombre)


def rejilla(nombre, modelo):
    g = ParamGridBuilder()
    # Rejillas justificadas solo con el AUC de VALIDACIÓN (nunca con el de test). Las cifras citadas son de
    # ejecuciones anteriores con la etiqueta anterior (solo préstamos terminados):
    # - LR: regParam 0 y 0,001 empataron en validación (0,7219 frente a 0,7218), así que se usa siempre una
    #   regularización L2 débil (elasticNetParam = 0); no garantiza coeficientes estables.
    # - DT: maxDepth 12 y 20 empataron en validación (0,7054); se mantiene la rejilla.
    # - RF: 200 árboles con profundidad 14 agotaba los 10 GB del driver; parallelism = 1.
    # - GBT: eligió la profundidad mínima de {3, 4, 5}; se desplaza la rejilla a {2, 3, 4}. Con la etiqueta a
    #   24 meses vuelve a elegir el mínimo (2) en B y en C (ver tuning_validacion.csv).
    if nombre == "LogisticRegression":
        g = g.addGrid(modelo.regParam, [0.0001, 0.001])
    elif nombre == "DecisionTree":
        g = g.addGrid(modelo.maxDepth, [12, 20]).addGrid(modelo.minInstancesPerNode, [500, 1000])
    elif nombre == "RandomForest":
        g = g.addGrid(modelo.numTrees, [100, 150]).addGrid(modelo.maxDepth, [12, 14])
    elif nombre == "GBT":
        g = g.addGrid(modelo.maxIter, [100, 200]).addGrid(modelo.maxDepth, [2, 3, 4])
    return g.build()


def en_borde(grid, params):
    """Hiperparámetros elegidos que están en el extremo de los valores probados."""
    avisos = []
    for nombre_p, v in params.items():
        valores = sorted({pm[p] for pm in grid for p in pm if p.name == nombre_p})
        if len(valores) > 1 and v in (valores[0], valores[-1]):
            avisos.append(f"{nombre_p}={v} ({'mínimo' if v == valores[0] else 'máximo'} de {valores})")
    return avisos


def evaluar(pred, evaluador_roc, evaluador_pr):
    """Métricas sobre un DataFrame de predicciones (columnas label, prediction, probability)."""
    auc_roc = evaluador_roc.evaluate(pred)
    auc_pr = evaluador_pr.evaluate(pred)
    cm = {(int(r["label"]), int(r["prediction"])): r["count"]
          for r in pred.groupBy("label", "prediction").count().collect()}
    tn, fp = cm.get((0, 0), 0), cm.get((0, 1), 0)
    fn, tp = cm.get((1, 0), 0), cm.get((1, 1), 0)
    n = tn + fp + fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(auc_roc=round(auc_roc, 4), auc_pr=round(auc_pr, 4), accuracy=round((tp + tn) / n, 4),
                precision_1=round(precision, 4), recall_1=round(recall, 4), f1_1=round(f1, 4),
                tn=tn, fp=fp, fn=fn, tp=tp)


def predecir(modelo, datos):
    """Solo las columnas que usan las métricas; se cachea porque se recorre 4 veces
    (AUC ROC, AUC PR, matriz de confusión y curva ROC). Liberar con unpersist()."""
    return modelo.transform(datos).select("label", "probability", "prediction") \
                 .persist(StorageLevel.MEMORY_AND_DISK)


def curva_roc(pred, nombre, bins=1000):
    """Puntos (fpr, tpr) de la curva ROC agrupando la probabilidad en 'bins' tramos (cálculo en Spark)."""
    agg = (pred.select(F.floor(vector_to_array("probability")[1] * bins).alias("b"), "label")
               .groupBy("b").agg(F.sum("label").alias("pos"), F.count("*").alias("n"))
               .orderBy(F.desc("b")).collect())
    P = sum(r["pos"] for r in agg)
    N = sum(r["n"] - r["pos"] for r in agg)
    tp = fp = 0
    puntos = [[nombre, 0.0, 0.0]]
    for r in agg:
        tp += r["pos"]
        fp += r["n"] - r["pos"]
        puntos.append([nombre, round(fp / N, 5), round(tp / P, 5)])
    return puntos


def nombres_features(df, col):
    """Nombre de cada posición del vector (sin el sufijo _imp de la columna imputada)."""
    attrs = df.schema[col].metadata["ml_attr"]["attrs"]
    nombres = {}
    for tipo in attrs.values():
        for a in tipo:
            nombres[a["idx"]] = a["name"]
    return [nombres[i].replace("_imp", "") for i in range(len(nombres))]


def leer_json(rutas):
    for ruta in rutas:
        if os.path.exists(ruta):
            with open(ruta, encoding="utf-8") as f:
                print("  Hiperparámetros leídos de", ruta)
                return json.load(f)
    return {}


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    muestrear_parquet = False
    if args.muestra is None:
        parquet = args.input or os.path.join(BASE, "data", "loans_clean.parquet")
        resultados = args.resultados or os.path.join(BASE, "resultados")
    else:
        parquet = args.input or os.path.join(BASE, "data", f"loans_clean_muestra_{etiqueta_muestra(args.muestra)}.parquet")
        resultados = args.resultados or os.path.join(BASE, "resultados_muestra")
        if not os.path.exists(parquet) and args.input is None and args.muestra < 1:
            parquet, muestrear_parquet = os.path.join(BASE, "data", "loans_clean.parquet"), True
    assert os.path.exists(parquet), f"No existe {parquet}: ejecuta antes 02_limpieza.py (con la misma --muestra)"
    os.makedirs(resultados, exist_ok=True)
    hacer_tuning = not args.sin_tuning
    t_inicio = time.time()

    spark = (SparkSession.builder
             .master(f"local[{args.cores}]")
             .appName("LendingClub-04-modelos")
             .config("spark.driver.memory", args.mem)
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.log.level", "ERROR")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    # metadatos del Parquet: los de su propia carpeta de resultados si existen
    ruta_meta = os.path.join(resultados, "columnas_finales.json")
    if not os.path.exists(ruta_meta):
        ruta_meta = os.path.join(BASE, "resultados", "columnas_finales.json")
    with open(ruta_meta, encoding="utf-8") as f:
        meta = json.load(f)
    categoricas, numericas = meta["categoricas"], meta["numericas"]
    imputar_en_pipeline = meta.get("nulos_permitidos", ["mths_since_recent_bc"])
    categoricas_lr = [c for c in categoricas if c != "grade"]   # LR interpretable: sin grade (queda sub_grade)

    # Misma lectura que 03_fuga.py (mismas columnas y orden): misma partición aleatoria
    df = spark.read.parquet(parquet).select("id", "issue_year", "label", *categoricas, *numericas)
    if muestrear_parquet:
        df = df.sample(fraction=args.muestra, seed=SEED)
        print(f"Aviso: no existe el Parquet de la muestra; se usa un {args.muestra:.0%} del Parquet completo")
    df = df.withColumn("label", F.col("label").cast("double"))
    print(f"Parquet: {parquet}\nResultados: {resultados}")

    # Comprobación previa: solo pueden tener nulos las columnas que imputa el Pipeline
    nulos = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in categoricas + numericas]).collect()[0]
    con_nulos = {c: nulos[c] for c in categoricas + numericas if nulos[c]}
    assert set(con_nulos) <= set(imputar_en_pipeline), \
        f"hay nulos en features que no imputa el Pipeline: {con_nulos}"
    print(f"Comprobación previa: solo tienen nulos las columnas que imputa el Pipeline: {con_nulos}")

    evaluador_roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability",
                                                  metricName="areaUnderROC")
    evaluador_pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability",
                                                 metricName="areaUnderPR")
    filas_metricas, puntos_roc, tiempos = [], [], []
    validacion_tuning = {}          # (experimento, modelo) -> [(params, auc_validacion), ...]
    ruta_part = os.path.join(resultados, "particiones.json")
    particiones = {}
    if os.path.exists(ruta_part):   # se conservan las de experimentos que no se ejecutan ahora
        with open(ruta_part, encoding="utf-8") as f:
            particiones = json.load(f)
    cab_metricas = ["experimento", "modelo", "pesos", "filas_train", "filas_test", "segundos_entreno",
                    "auc_roc", "auc_pr", "accuracy", "precision_1", "recall_1", "f1_1",
                    "tn", "fp", "fn", "tp", "parametros"]

    def guardar_metricas():
        escribir_csv(os.path.join(resultados, "metricas_modelos.csv"), filas_metricas, cab_metricas)

    def guardar_tuning():
        """AUC de validación de todas las combinaciones de B (TrainValidationSplit) y C (validación
        temporal). Se conservan las filas de un experimento que no se ha ajustado en esta ejecución."""
        ruta = os.path.join(resultados, "tuning_validacion.csv")
        ajustados = {e for e, _ in validacion_tuning}
        previas = []
        if os.path.exists(ruta):
            with open(ruta, encoding="utf-8") as f:
                previas = [[r["experimento"], r["modelo"], r["parametros"], r["auc_validacion"]]
                           for r in csv.DictReader(f) if r.get("experimento") not in ajustados]
        nuevas = [[e, m, json.dumps(p), a] for (e, m), filas in validacion_tuning.items() for p, a in filas]
        orden = {"B": 0, "C": 1}
        todas = sorted(previas + nuevas, key=lambda r: orden.get(r[0], 2))   # sort estable: B y luego C
        escribir_csv(ruta, todas, ["experimento", "modelo", "parametros", "auc_validacion"])

    def registrar(exp, nombre, pesos, n_tr, n_te, segs, m, params=""):
        filas_metricas.append([exp, nombre, "si" if pesos else "no", n_tr, n_te, round(segs, 1),
                               m["auc_roc"], m["auc_pr"], m["accuracy"], m["precision_1"],
                               m["recall_1"], m["f1_1"], m["tn"], m["fp"], m["fn"], m["tp"], params])
        guardar_metricas()
        print(f"  [{exp}] {nombre:<18} pesos={'si' if pesos else 'no'}  AUC={m['auc_roc']:.4f}  "
              f"AUC-PR={m['auc_pr']:.4f}  acc={m['accuracy']:.4f}  recall1={m['recall_1']:.4f}  "
              f"F1={m['f1_1']:.4f}  ({segs:.0f} s)")

    def benchmark_subgrade(test_df, exp):
        """AUC de la nota de Lending Club (A1=1 ... G5=35) usada como puntuación."""
        orden = (F.ascii(F.substring("sub_grade", 1, 1)) - F.lit(ord("A"))) * 5 + F.substring("sub_grade", 2, 1).cast("int")
        d = test_df.select(F.col("label"), orden.cast("double").alias("score"))
        ev = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="score", metricName="areaUnderROC")
        auc = ev.evaluate(d)
        ev.setMetricName("areaUnderPR")
        auc_pr = ev.evaluate(d)
        filas_metricas.append([exp, "Nota Lending Club (sub_grade)", "-", "-", test_df.count(), 0,
                               round(auc, 4), round(auc_pr, 4), "", "", "", "", "", "", "", "", ""])
        guardar_metricas()
        print(f"  [{exp}] Nota Lending Club (sub_grade)  AUC={auc:.4f}  AUC-PR={auc_pr:.4f}")

    # -----------------------------------------------------------------------
    # Partición aleatoria 80/20 (experimentos A y B), la misma que la prueba de fuga
    # -----------------------------------------------------------------------
    if "A" in args.experimentos or "B" in args.experimentos:
        train_raw, test_raw = df.randomSplit([0.8, 0.2], seed=SEED)
        tasa = train_raw.agg(F.avg("label")).collect()[0][0]
        t = time.time()
        prep = preparacion(categoricas, numericas, categoricas_lr, imputar_en_pipeline).fit(train_raw)
        tiempos.append(["preparacion_aleatoria", round(time.time() - t, 1)])
        transformado = prep.transform(train_raw)
        # Nombres de cada posición del vector (StandardScaler pierde los metadatos, por eso f_lr_raw)
        nombres_lr = nombres_features(transformado, "f_lr_raw")
        nombres_arbol = [n.replace("_idx", "") for n in nombres_features(transformado, "f_arbol")]
        train = con_pesos(transformado, tasa).select("label", "peso", "f_arbol", "f_lr", "sub_grade") \
            .persist(StorageLevel.MEMORY_AND_DISK)
        test = prep.transform(test_raw).select("label", "f_arbol", "f_lr", "sub_grade") \
            .persist(StorageLevel.MEMORY_AND_DISK)
        n_tr, n_te = train.count(), test.count()
        tasa_te = test.agg(F.avg("label")).collect()[0][0]
        particiones["B"] = {"train": n_tr, "test": n_te, "tasa_train": round(tasa, 6), "tasa_test": round(tasa_te, 6)}
        print(f"\nPartición aleatoria 80/20 (la misma de la prueba de fuga): train {n_tr:,} | test {n_te:,} | "
              f"impago en train {tasa:.2%} | en test {tasa_te:.2%}")
        print(f"Mediana de {', '.join(imputar_en_pipeline)} aprendida por el Imputer con el train: "
              f"{prep.stages[0].surrogateDF.first()[0]}")
        print(f"Features: árboles {len(categoricas) + len(numericas)} columnas | regresión logística (sin grade) "
              f"{len(nombres_lr)} posiciones tras one-hot")
        print(f"Pesos: impago = {0.5 / tasa:.3f}, pagado = {0.5 / (1 - tasa):.3f}")
        benchmark_subgrade(test, "aleatoria")

    if "A" in args.experimentos:
        print("\nExperimento A: parámetros por defecto, sin y con pesos de clase")
        for nombre in MODELOS:
            for pesos in (False, True):
                t = time.time()
                modelo = crear_modelo(nombre, pesos).fit(train)
                segs = time.time() - t
                pred = predecir(modelo, test)
                registrar("A_defecto", nombre, pesos, n_tr, n_te, segs, evaluar(pred, evaluador_roc, evaluador_pr))
                if pesos:
                    puntos_roc += curva_roc(pred, f"{nombre} (defecto)")
                pred.unpersist()
        fa = [f for f in filas_metricas if f[0] == "A_defecto"]
        print("  Efecto de los pesos (sin -> con):")
        for nombre in MODELOS:
            s = next(f for f in fa if f[1] == nombre and f[2] == "no")
            c = next(f for f in fa if f[1] == nombre and f[2] == "si")
            print(f"    {nombre:<18} AUC ROC {s[6]:.4f} -> {c[6]:.4f} ({c[6] - s[6]:+.4f}) | "
                  f"AUC PR {s[7]:.4f} -> {c[7]:.4f}")

    mejores = {}
    if "B" in args.experimentos:
        print("\nExperimento B: " + ("ajuste con TrainValidationSplit (con pesos)" if hacer_tuning
                                     else "sin ajuste: hiperparámetros guardados"))
        importancias = []
        if not hacer_tuning:
            mejores = leer_json([os.path.join(resultados, "mejores_hiperparametros.json"),
                                 os.path.join(BASE, "resultados", "mejores_hiperparametros.json")])
        for nombre in MODELOS:
            if hacer_tuning:
                base = crear_modelo(nombre, True)
                grid = rejilla(nombre, base)
                tvs = TrainValidationSplit(estimator=base, estimatorParamMaps=grid, evaluator=evaluador_roc,
                                           trainRatio=0.8, seed=SEED,
                                           # RF y GBT de uno en uno: dos bosques profundos a la vez no caben en memoria
                                           parallelism=1 if nombre in ("RandomForest", "GBT") else 2)
                # RF y GBT son lentos: se ajustan con una fracción del train
                datos_tuning = train if nombre in ("LogisticRegression", "DecisionTree") \
                    else train.sample(fraction=args.frac_tuning, seed=SEED)
                t = time.time()
                tvs_model = tvs.fit(datos_tuning)
                segs_tuning = time.time() - t
                idx_mejor = max(range(len(grid)), key=lambda i: tvs_model.validationMetrics[i])
                params = {p.name: v for p, v in grid[idx_mejor].items()}
                mejores[nombre] = params
                print(f"  {nombre}: {len(grid)} combinaciones en {segs_tuning:.0f} s -> mejor {params} "
                      f"(AUC validación {tvs_model.validationMetrics[idx_mejor]:.4f})")
                bordes = en_borde(grid, params)
                if bordes:
                    print(f"    AVISO: valor en el borde de la rejilla: {'; '.join(bordes)}")
                validacion_tuning[("B", nombre)] = sorted(
                    [({p.name: v for p, v in pm.items()}, round(m, 4))
                     for pm, m in zip(grid, tvs_model.validationMetrics)], key=lambda t_: -t_[1])
                tiempos.append([f"tuning_{nombre}", round(segs_tuning, 1)])

            # Reentrenar la mejor combinación con TODO el train
            params = mejores.get(nombre, {})
            final = crear_modelo(nombre, True)
            for k, v in params.items():
                final.set(final.getParam(k), v)
            t = time.time()
            modelo = final.fit(train)
            segs = time.time() - t
            pred = predecir(modelo, test)
            registrar("B_ajustado", nombre, True, n_tr, n_te, segs,
                      evaluar(pred, evaluador_roc, evaluador_pr), json.dumps(params))
            puntos_roc += curva_roc(pred, f"{nombre} (ajustado)")
            pred.unpersist()

            # Importancia de variables (LR: coeficientes sobre variables escaladas, sin grade)
            if nombre == "LogisticRegression":
                for i, c in enumerate(modelo.coefficients.toArray()):
                    importancias.append([nombre, nombres_lr[i], round(float(c), 6)])
            elif nombre in ("RandomForest", "GBT"):
                for i, v in enumerate(modelo.featureImportances.toArray()):
                    importancias.append([nombre, nombres_arbol[i], round(float(v), 6)])
        importancias.sort(key=lambda r: (r[0], -abs(r[2])))
        escribir_csv(os.path.join(resultados, "importancia_variables.csv"), importancias,
                     ["modelo", "variable", "importancia_o_coeficiente"])
        if hacer_tuning:
            with open(os.path.join(resultados, "mejores_hiperparametros.json"), "w", encoding="utf-8") as f:
                json.dump(mejores, f, indent=2)
            guardar_tuning()

    if puntos_roc:   # curvas de A (con pesos) y B, como en el notebook
        escribir_csv(os.path.join(resultados, "curvas_roc.csv"), puntos_roc, ["modelo", "fpr", "tpr"])
    if "A" in args.experimentos or "B" in args.experimentos:
        train.unpersist()
        test.unpersist()

    # -----------------------------------------------------------------------
    # Experimento C: validación temporal (ajuste 2012-2014 -> validación 2015;
    # final 2012-2015 -> test 2016)
    # -----------------------------------------------------------------------
    if "C" in args.experimentos:
        anio_test = ANIO_FIN_TRAIN + 1
        print(f"\nExperimento C: validación temporal (ajuste 2012-{ANIO_FIN_TRAIN - 1} -> validación {ANIO_FIN_TRAIN}; "
              f"final 2012-{ANIO_FIN_TRAIN} -> test {anio_test})")
        if not mejores:   # hiperparámetros de B (solo como respaldo si no hay ajuste ni fichero de C)
            mejores = leer_json([os.path.join(resultados, "mejores_hiperparametros.json"),
                                 os.path.join(BASE, "resultados", "mejores_hiperparametros.json")])
        # Cambios de producto entre años (tabla limpia)
        cambios = (df.filter(F.col("issue_year").between(2014, anio_test)).groupBy("issue_year").agg(
            F.count("*").alias("n"),
            F.round(100 * F.avg((F.col("application_type") == "Joint App").cast("double")), 2).alias("pct_joint_app"),
            F.round(100 * F.avg((F.col("loan_amnt") > 35000).cast("double")), 2).alias("pct_mas_35000"),
            F.round(100 * F.avg((F.col("initial_list_status") == "w").cast("double")), 1).alias("pct_initial_list_w"),
            F.round(100 * F.avg("label"), 2).alias("tasa_impago_pct")).orderBy("issue_year").collect())
        print("  Cambios de producto (año: n, % Joint App, % > 35.000, % initial_list_status w, tasa %):")
        for r in cambios:
            print(f"    {r['issue_year']}: {r['n']:,}, {r['pct_joint_app']}, {r['pct_mas_35000']}, "
                  f"{r['pct_initial_list_w']}, {r['tasa_impago_pct']}")
        escribir_csv(os.path.join(resultados, "cambios_producto.csv"), [list(r) for r in cambios],
                     ["issue_year", "n", "pct_joint_app", "pct_mas_35000", "pct_initial_list_w", "tasa_impago_pct"])

        aj_raw = df.filter(F.col("issue_year").between(2012, ANIO_FIN_TRAIN - 1))   # ajuste de la validación temporal
        val_raw = df.filter(F.col("issue_year") == ANIO_FIN_TRAIN)                  # validación (2015)
        tr_raw = df.filter(F.col("issue_year").between(2012, ANIO_FIN_TRAIN))        # train final (2012-2015)
        te_raw = df.filter(F.col("issue_year") == anio_test)                         # test (2016)
        r_aj = aj_raw.agg(F.count("*").alias("n"), F.avg("label").alias("tasa")).first()
        r_val = val_raw.agg(F.count("*").alias("n"), F.avg("label").alias("tasa")).first()
        print(f"  Validación temporal: ajuste 2012-{ANIO_FIN_TRAIN - 1} {r_aj['n']:,} (impago {r_aj['tasa']:.2%}) | "
              f"validación {ANIO_FIN_TRAIN} {r_val['n']:,} (impago {r_val['tasa']:.2%})")

        mejores_c = {}
        if hacer_tuning:
            prep_aj = preparacion(categoricas, numericas, categoricas_lr, imputar_en_pipeline).fit(aj_raw)
            aj = con_pesos(prep_aj.transform(aj_raw), r_aj["tasa"]).select("label", "peso", "f_arbol", "f_lr") \
                .persist(StorageLevel.MEMORY_AND_DISK)
            val = prep_aj.transform(val_raw).select("label", "f_arbol", "f_lr").persist(StorageLevel.MEMORY_AND_DISK)
            _ = aj.count(), val.count()
            for nombre in MODELOS:
                base = crear_modelo(nombre, True)
                grid = rejilla(nombre, base)
                datos_aj = aj if nombre in ("LogisticRegression", "DecisionTree") else \
                    aj.sample(fraction=args.frac_tuning, seed=SEED).persist(StorageLevel.MEMORY_AND_DISK)
                t = time.time()
                aucs = [evaluador_roc.evaluate(base.fit(datos_aj, pm).transform(val).select("label", "probability"))
                        for pm in grid]
                segs_tuning = time.time() - t
                if datos_aj is not aj:
                    datos_aj.unpersist()
                idx_mejor = max(range(len(grid)), key=lambda i: aucs[i])
                mejores_c[nombre] = {p.name: v for p, v in grid[idx_mejor].items()}
                validacion_tuning[("C", nombre)] = sorted(
                    [({p.name: v for p, v in pm.items()}, round(a, 4)) for pm, a in zip(grid, aucs)],
                    key=lambda t_: -t_[1])
                tiempos.append([f"tuning_C_{nombre}", round(segs_tuning, 1)])
                print(f"  {nombre}: {len(grid)} combinaciones en {segs_tuning:.0f} s -> mejor {mejores_c[nombre]} "
                      f"(AUC validación {ANIO_FIN_TRAIN}: {aucs[idx_mejor]:.4f}; elegido en B: {mejores.get(nombre, {})})")
                bordes = en_borde(grid, mejores_c[nombre])
                if bordes:
                    print(f"    AVISO: valor en el borde de la rejilla: {'; '.join(bordes)}")
            aj.unpersist()
            val.unpersist()
            with open(os.path.join(resultados, "mejores_hiperparametros_C.json"), "w", encoding="utf-8") as f:
                json.dump(mejores_c, f, indent=2)
            guardar_tuning()
        else:
            mejores_c = leer_json([os.path.join(resultados, "mejores_hiperparametros_C.json"),
                                   os.path.join(BASE, "resultados", "mejores_hiperparametros_C.json")])
            if not mejores_c:
                mejores_c = dict(mejores)
                print("  No hay mejores_hiperparametros_C.json: se usan los de B")

        # Modelo final: preparación, pesos y modelo con 2012-2015; evaluación única en 2016
        tasa_c = tr_raw.agg(F.avg("label")).collect()[0][0]
        prep_c = preparacion(categoricas, numericas, categoricas_lr, imputar_en_pipeline).fit(tr_raw)
        train_c = con_pesos(prep_c.transform(tr_raw), tasa_c).select("label", "peso", "f_arbol", "f_lr", "sub_grade") \
            .persist(StorageLevel.MEMORY_AND_DISK)
        test_c = prep_c.transform(te_raw).select("label", "f_arbol", "f_lr", "sub_grade") \
            .persist(StorageLevel.MEMORY_AND_DISK)
        n_tr_c, n_te_c = train_c.count(), test_c.count()
        tasa_te_c = test_c.agg(F.avg("label")).collect()[0][0]
        print(f"  Final: train 2012-{ANIO_FIN_TRAIN} {n_tr_c:,} (impago {tasa_c:.2%}) | "
              f"test {anio_test} {n_te_c:,} (impago {tasa_te_c:.2%})")
        benchmark_subgrade(test_c, "temporal")
        for nombre in MODELOS:
            modelo_c = crear_modelo(nombre, True)
            params = mejores_c.get(nombre, {})
            for k, v in params.items():
                modelo_c.set(modelo_c.getParam(k), v)
            t = time.time()
            modelo = modelo_c.fit(train_c)
            segs = time.time() - t
            pred = predecir(modelo, test_c)
            registrar("C_temporal", nombre, True, n_tr_c, n_te_c, segs,
                      evaluar(pred, evaluador_roc, evaluador_pr), json.dumps(params))
            pred.unpersist()
        train_c.unpersist()
        test_c.unpersist()
        particiones["C"] = {"train": n_tr_c, "test": n_te_c, "tasa_train": round(tasa_c, 6),
                            "tasa_test": round(tasa_te_c, 6), "ajuste_train": r_aj["n"], "ajuste_val": r_val["n"],
                            "tasa_ajuste_train": round(r_aj["tasa"], 6), "tasa_ajuste_val": round(r_val["tasa"], 6)}

    with open(ruta_part, "w", encoding="utf-8") as f:
        json.dump(particiones, f, indent=2)
    tiempos.append(["total", round(time.time() - t_inicio, 1)])
    escribir_csv(os.path.join(resultados, "tiempos_modelos.csv"), tiempos, ["fase", "segundos"])
    print(f"\nTiempo total: {time.time() - t_inicio:.0f} s. Resultados en {resultados}")
    spark.stop()


if __name__ == "__main__":
    main()
