"""
05_escalabilidad.py
Experimento de escalabilidad del trabajo final: cuánto se acelera Spark al pasar de 1 a 16
hilos (local[p]) en las fases reales del proyecto, y cómo influyen el formato y el volumen
de los datos. Continúa el estudio de la semana 8 (speedup S(p) = T(1)/T(p), eficiencia
E(p) = S(p)/p y fracción serie de Amdahl), ahora sobre los datos de Lending Club.

Experimentos (cada medición en un proceso Spark NUEVO, para que ni la caché de Spark ni la
JVM de una medición contaminen la siguiente):
  E1 etl       Lectura del CSV de concedidos (1,7 GB, 151 columnas) con el esquema declarado
               de 02_limpieza.py, filas basura, conversión de tipos, etiqueta a 24 meses,
               reglas de filas, imputaciones y escritura del Parquet limpio (en una carpeta
               temporal que se borra después). Es la limpieza de 02_limpieza.py sin los
               recuentos ni las comprobaciones con assert, que solo validan (dos pasadas por
               el CSV: la fecha de corte y la escritura). Reutiliza el esquema, las listas
               de columnas y las constantes de la etiqueta de 02_limpieza.py.
  E2 consulta  La misma consulta analítica (ventana por año y grade + groupBy con cinco
               agregados + rank por año) sobre distintos formatos:
                 csv             CSV descomprimido (divisible: una tarea por bloque)
                 csv_gz          el mismo CSV en .gz (NO divisible: una sola tarea lee todo)
                 parquet_crudo   el mismo CSV convertido a Parquet (mismas filas y columnas;
                                 se crea una vez en data/escalabilidad/ y se mide lo que cuesta)
                 parquet_limpio  data/loans_clean.parquet (tabla final de 02_limpieza.py)
                 csv_rechazados  CSV de rechazados (1,8 GB, 27,6 millones de filas): solicitudes
                                 por año y estado, con la misma estructura de consulta
  E3 modelo    Entrenamiento SparkML sobre el Parquet limpio con el Pipeline de 04_modelos.py
               (Imputer, StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler, pesos
               de clase), partición 80/20 seed 42 y AUC en test. A diferencia de 04_modelos.py,
               los datos se reparten en bloques iguales por hash de id y train y test se
               cachean antes de ajustar el Pipeline (buena práctica que evita releer el Parquet
               en cada etapa):
                 LR   LogisticRegression, regParam 0,0001 (elegido en el experimento B)
                 GBT  GBTClassifier, maxDepth 2, maxIter 50 (acotado para limitar el tiempo)
  E4 volumen   La consulta de E2 sobre el Parquet crudo con 0,25 / 0,5 / 1 / 2 / 4 veces los
               datos (subconjuntos de ficheros o ficheros repetidos), con el máximo de cores.

Método:
  - Mismo reparto del trabajo en tareas para todo p: spark.sql.files.minPartitionNum y
    spark.sql.shuffle.partitions se fijan a --particiones (16). Así solo cambia cuántas
    tareas se ejecutan a la vez, no cuántas hay (con el valor por defecto, el tamaño de los
    bloques de lectura dependería de p).
  - Se mide dentro del proceso, desde que la SparkSession está creada (y ha ejecutado un trabajo
    trivial que inicializa el motor) hasta que termina la acción ("segundos"); el arranque de la
    JVM, igual para todo p, queda aparte ("segundos_proceso" es el tiempo total del proceso).
  - Una ejecución de calentamiento por experimento y formato (descartada: carga los ficheros
    en la caché de disco del sistema operativo) y --reps repeticiones. El bucle de cores va
    dentro del de repeticiones, para que una deriva lenta (temperatura, procesos en segundo
    plano) se reparta entre todos los p en lugar de sesgar uno.
  - Los resultados se guardan tras CADA medición en resultados/escalabilidad.json (crudos) y
    resultados/escalabilidad.csv. Si se corta, --reanudar salta las mediciones ya hechas.
  - Al terminar se llama a 06_graficas_escalabilidad.py (tablas, speedup, eficiencia, Amdahl,
    figuras y resultados/escalabilidad_resumen.json).

Duración estimada en el portátil (Ryzen 7 5700U, 16 hilos, SSD), calibrada con el contenedor de
validación y con los tiempos del notebook: con los valores por defecto (3 repeticiones +
calentamiento, cores 1 2 4 8 16, E1 a E4, 144 mediciones) unas 1 h 50 min, a lo que se suma
menos de un minuto para crear el Parquet crudo la primera vez. Es orientativo:
python 05_escalabilidad.py --estimar muestra el plan y la estimación sin ejecutar nada. Lo que
más pesa son los modelos (E3, casi la mitad), las ejecuciones con 1 y 2 cores y el .gz, que tarda
lo mismo con cualquier p. Para reducirlo:
    --rapido                     1 repetición + calentamiento, cores 1 4 16 (unos 30 min)
    --reps 2                     unos 75 min
    --cores 1 4 16               unos 70 min con 3 repeticiones
    --experimentos E2 E4         solo formatos y volumen (unos 40 min)
    --formatos csv csv_gz parquet_crudo y --modelos LR acotan E2 y E3

Uso (desde la carpeta Semana 10, con el Parquet limpio ya generado por 02_limpieza.py):
    python 05_escalabilidad.py                      -> todo, valores por defecto
    python 05_escalabilidad.py --rapido             -> versión corta
    python 05_escalabilidad.py --reanudar           -> continúa una ejecución cortada
    python 05_escalabilidad.py --estimar            -> plan y duración estimada, sin ejecutar
    python 05_escalabilidad.py --experimentos E2 --cores 1 16 --reps 1
    python 05_escalabilidad.py --muestra 0.05 --rapido   -> prueba funcional con un 5 % de las
                                                       filas (resultados_muestra/; los tiempos
                                                       no son representativos)
    python 05_escalabilidad.py --solo-graficas      -> regenera tablas y figuras

Entradas (data/): accepted_2007_to_2018q4.csv/accepted_2007_to_2018Q4.csv,
accepted_2007_to_2018Q4.csv.gz (el fichero de Kaggle; si falta, se omite csv_gz),
rejected_2007_to_2018q4.csv/rejected_2007_to_2018Q4.csv y loans_clean.parquet.
Salidas: resultados/escalabilidad.json, escalabilidad.csv y, con 06, escalabilidad_resumen.json,
escalabilidad_tabla.csv y las figuras escalabilidad_*.png. Usa unos 0,4 GB de disco en
data/escalabilidad/ (Parquet crudo), que se pueden borrar al terminar.
"""
import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import argparse
import csv
import glob
import importlib.util
import json
import platform
import shutil
import subprocess
import time
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
SEED = 42
MARCA = "@@RESULTADO@@"

EXPERIMENTOS = ["E1", "E2", "E3", "E4"]
NOMBRE_EXP = {"E1": "etl", "E2": "consulta", "E3": "modelo", "E4": "volumen"}
FORMATOS_E2 = ["csv", "csv_gz", "parquet_crudo", "parquet_limpio", "csv_rechazados"]
MODELOS_E3 = ["LR", "GBT"]
VOLUMENES_E4 = [0.25, 0.5, 1, 2, 4]
PARAMS_E3 = {"LR": {"regParam": 0.0001}, "GBT": {"maxIter": 50, "maxDepth": 2}}

# Estimación a priori de la duración (segundos medidos dentro del proceso con 1 core, fracción
# serie de Amdahl y tiempo fijo del proceso). Calibrada con el contenedor de validación y con los
# tiempos del notebook en el portátil (lectura + perfil 210 s y limpieza 69 s con 16 hilos).
ARRANQUE_S = 8
REF = {
    ("E1", "csv"): (77, 0.15), ("E2", "csv"): (20, 0.25), ("E2", "csv_gz"): (22, 0.95),
    ("E2", "parquet_crudo"): (12, 0.40), ("E2", "parquet_limpio"): (6, 0.50),
    ("E2", "csv_rechazados"): (88, 0.10), ("E3", "LR"): (160, 0.25), ("E3", "GBT"): (220, 0.30),
    ("E4", "parquet_crudo"): (12, 0.40),
}


# ---------------------------------------------------------------------------
# Utilidades comunes
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Experimento de escalabilidad (speedup, formatos y volumen)")
    p.add_argument("--cores", type=int, nargs="+", default=None, help="hilos de local[p] (por defecto 1 2 4 8 16)")
    p.add_argument("--reps", type=int, default=None, help="repeticiones por configuración (por defecto 3)")
    p.add_argument("--sin-calentamiento", action="store_true", help="no hacer la ejecución de calentamiento")
    p.add_argument("--experimentos", nargs="+", default=EXPERIMENTOS, choices=EXPERIMENTOS)
    p.add_argument("--formatos", nargs="+", default=FORMATOS_E2, choices=FORMATOS_E2, help="formatos de E2")
    p.add_argument("--modelos", nargs="+", default=MODELOS_E3, choices=MODELOS_E3, help="modelos de E3")
    p.add_argument("--volumenes", type=float, nargs="+", default=VOLUMENES_E4, help="factores de volumen de E4")
    p.add_argument("--rapido", action="store_true", help="1 repetición + calentamiento y cores 1 4 16")
    p.add_argument("--mem", default="10g", help="memoria del driver (por defecto 10g, como el notebook)")
    p.add_argument("--particiones", type=int, default=16,
                   help="tareas de lectura y de shuffle, iguales para todo p (por defecto 16)")
    p.add_argument("--muestra", type=float, default=None,
                   help="fracción (0, 1) de las filas para una prueba funcional (resultados_muestra/)")
    p.add_argument("--datos", default=None, help="carpeta de datos (por defecto data/)")
    p.add_argument("--resultados", default=None, help="carpeta de resultados")
    p.add_argument("--reanudar", action="store_true", help="saltar las mediciones ya guardadas")
    p.add_argument("--estimar", action="store_true", help="mostrar el plan y la duración estimada y salir")
    p.add_argument("--timeout", type=int, default=3600, help="segundos máximos por medición (por defecto 3600)")
    p.add_argument("--sin-graficas", action="store_true", help="no llamar a 06_graficas_escalabilidad.py")
    p.add_argument("--solo-graficas", action="store_true", help="solo regenerar tablas y figuras")
    p.add_argument("--worker", default=None, help=argparse.SUPPRESS)   # uso interno: una medición
    return p.parse_args()


def rutas_datos(datos, muestra):
    sufijo = "" if muestra is None else f"_muestra_{muestra:g}"
    return {
        "csv": os.path.join(datos, "accepted_2007_to_2018q4.csv", "accepted_2007_to_2018Q4.csv"),
        "csv_gz": os.path.join(datos, "accepted_2007_to_2018Q4.csv.gz"),
        "csv_rechazados": os.path.join(datos, "rejected_2007_to_2018q4.csv", "rejected_2007_to_2018Q4.csv"),
        "parquet_limpio": os.path.join(datos, "loans_clean.parquet"),
        "parquet_crudo": os.path.join(datos, "escalabilidad", f"accepted_crudo{sufijo}.parquet"),
        "tmp": os.path.join(datos, "escalabilidad"),
    }


def tamano(ruta):
    if os.path.isfile(ruta):
        return os.path.getsize(ruta)
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(ruta) for f in fs
               if not f.startswith((".", "_")))


def ficheros_parquet(ruta):
    return sorted(glob.glob(os.path.join(ruta, "part-*.parquet")))


def borrar(ruta):
    """Borra una carpeta temporal (en Windows algún fichero puede seguir bloqueado un instante)."""
    for intento in range(5):
        if not os.path.exists(ruta):
            return
        shutil.rmtree(ruta, ignore_errors=intento < 4)
        time.sleep(0.5)


def cargar_modulo(nombre_fichero, alias):
    """Importa 02_limpieza.py o 04_modelos.py (su nombre empieza por un dígito); su main() no se ejecuta."""
    spec = importlib.util.spec_from_file_location(alias, os.path.join(BASE, nombre_fichero))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Modo worker: UNA medición en un proceso Spark nuevo
# ---------------------------------------------------------------------------
def crear_spark(cores, mem, particiones):
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder
             .master(f"local[{cores}]")
             .appName(f"LendingClub-05-escalabilidad-{cores}")
             .config("spark.driver.memory", mem)
             .config("spark.sql.shuffle.partitions", str(particiones))
             .config("spark.sql.files.minPartitionNum", str(particiones))
             .config("spark.ui.enabled", "false")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.log.level", "ERROR")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def leer_csv_aceptados(spark, L, ruta):
    """Lectura con el esquema declarado de 02_limpieza.py (todo texto); vale para .csv y .csv.gz."""
    return (spark.read.option("header", "true").option("quote", '"').option("escape", '"')
            .option("mode", "PERMISSIVE").schema(L.ESQUEMA).csv(ruta))


def trabajo_etl(spark, L, ruta_csv, salida, muestra):
    """E1: limpieza de 02_limpieza.py sin recuentos ni asserts (mismas reglas y mismo resultado)."""
    from pyspark.sql import functions as F
    df = leer_csv_aceptados(spark, L, ruta_csv)
    if muestra:
        df = df.sample(fraction=muestra, seed=SEED)
    df = df.filter(F.coalesce(F.col("id").rlike(r"^[0-9]+$"), F.lit(False)))
    conservar = [c for c, d, _ in L.COLUMNAS if d in ("id", "num", "cat", "fecha", "auxiliar", "etiqueta")]
    df = df.select(*conservar, *L.AUX_ETIQUETA)

    t = {c: F.trim(F.col(c)) for c in df.columns}
    conv = {c: t[c].try_cast("double") for c in L.NUM_DIRECTAS}
    conv["int_rate"] = F.regexp_replace(t["int_rate"], "%", "").try_cast("double")
    conv["revol_util"] = F.regexp_replace(t["revol_util"], "%", "").try_cast("double")
    conv["term_months"] = F.regexp_extract(t["term"], r"^(\d+)\s*months$", 1).try_cast("int")
    conv["emp_length_years"] = (
        F.when(t["emp_length"] == "< 1 year", F.lit(0))
         .when(t["emp_length"] == "10+ years", F.lit(10))
         .when(t["emp_length"].rlike(r"^[1-9] years?$"),
               F.regexp_extract(t["emp_length"], r"^([1-9])", 1).try_cast("int"))
         .otherwise(F.lit(None).cast("int")))
    for c in ("issue_d", "earliest_cr_line", "last_pymnt_d"):
        conv[c] = L.mes_anio_a_fecha(F.col(c))
    df = df.select("id", t["loan_status"].alias("loan_status"), *[conv[c].alias(c) for c in conv],
                   *[t[c].alias(c) for c in L.CATEGORICAS])

    # etiqueta a 24 meses (primera pasada: fecha de corte calculada de los datos)
    corte = df.agg(F.max("last_pymnt_d")).first()[0]
    hm = L.HORIZONTE_MESES + L.MARGEN_MESES
    d_lp = F.coalesce(F.months_between("last_pymnt_d", "issue_d"), F.lit(0.0))
    d_cuo = F.round((F.col("total_rec_prncp") + F.col("total_rec_int")) / F.col("installment"))
    df = (df.filter(F.col("issue_d") <= F.add_months(F.lit(corte), -hm))
            .withColumn("label", (F.col("loan_status").isin(L.ESTADOS_IMPAGO)
                                  & (F.least(d_lp, d_cuo) < L.HORIZONTE_MESES)).cast("int"))
            .drop(*L.AUX_ETIQUETA))

    # reglas de filas (pasos 5a a 5g de 02_limpieza.py)
    es_joint = F.col("application_type") == "Joint App"
    df = (df.filter(F.col("tot_cur_bal").isNotNull())
            .withColumn("annual_inc", F.when(es_joint, F.col("annual_inc_joint")).otherwise(F.col("annual_inc")))
            .withColumn("dti", F.when(es_joint, F.col("dti_joint")).otherwise(F.col("dti")))
            .drop("annual_inc_joint", "dti_joint")
            .filter(F.col("dti").isNotNull() & (F.col("dti") >= 0) & (F.col("dti") <= 100))
            .filter(F.col("annual_inc") > 0)
            .filter(F.col("earliest_cr_line").isNotNull() & (F.col("earliest_cr_line") <= F.col("issue_d")))
            .filter(~(F.col("revol_util").isNull() & (F.col("revol_bal") > 0)))
            .filter(F.col("revol_util").isNull() | (F.col("revol_util") <= 150)))
    for c in L.NULOS_RESIDUALES_ELIMINAR_FILA:
        df = df.filter(F.col(c).isNotNull())

    # imputaciones con significado (paso 6; mths_since_recent_bc se queda nula) y derivadas
    df = (df.withColumn("issue_year", F.year("issue_d"))
            .withColumn("emp_length_desconocida", F.col("emp_length_years").isNull().cast("double"))
            .fillna({"emp_length_years": 0, "revol_util": 0.0, "mths_since_recent_inq": 25.0,
                     "mo_sin_old_il_acct": 0.0, "bc_util": 0.0, "bc_open_to_buy": 0.0,
                     "percent_bc_gt_75": 0.0, "num_tl_120dpd_2m": 0.0})
            .withColumn("fico_score", (F.col("fico_range_low") + F.col("fico_range_high")) / 2.0)
            .withColumn("credit_hist_months", F.round(F.months_between("issue_d", "earliest_cr_line")).cast("double"))
            .withColumn("term_months", F.col("term_months").cast("double"))
            .withColumn("emp_length_years", F.col("emp_length_years").cast("double"))
            .withColumn("home_ownership", F.when(F.col("home_ownership").isin("ANY", "OTHER", "NONE"), F.lit("OTHER"))
                        .otherwise(F.col("home_ownership"))))
    final = df.select("id", "issue_d", "issue_year", "label", *L.CATEGORICAS, *L.NUMERICAS)
    final.write.mode("overwrite").parquet(salida)      # segunda pasada por el CSV


def consulta(d, clave):
    """Consulta de E2: media por (anio, clave) con una ventana sobre TODAS las filas (shuffle de
    todas ellas), groupBy con agregados sobre la misma clave y rank por año sobre el resultado."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F
    w = Window.partitionBy("anio", clave)
    d = d.withColumn("sobre_media", (F.col("importe") > F.avg("importe").over(w)).cast("int"))
    agg = d.groupBy("anio", clave).agg(F.count("*").alias("n"), F.sum("importe").alias("importe_total"),
                                       F.avg("tipo").alias("tipo_medio"), F.avg("malo").alias("tasa_mala"),
                                       F.avg("sobre_media").alias("pct_sobre_media"))
    res = agg.withColumn("rank_tasa", F.rank().over(Window.partitionBy("anio").orderBy(F.desc("tasa_mala"))))
    filas = res.collect()
    return sum(r["n"] for r in filas), round(sum(r["importe_total"] or 0 for r in filas))


def datos_consulta(spark, L, formato, ruta, muestra, ficheros=None):
    """DataFrame (anio, clave, importe, tipo, malo) de cada formato; las conversiones de texto
    son las mismas en csv, csv_gz y parquet_crudo (mismo contenido)."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import StringType, StructField, StructType
    if formato == "csv_rechazados":
        cols = ["Amount Requested", "Application Date", "Loan Title", "Risk_Score", "Debt-To-Income Ratio",
                "Zip Code", "State", "Employment Length", "Policy Code"]
        esquema = StructType([StructField(c, StringType(), True) for c in cols])
        df = spark.read.option("header", "true").schema(esquema).csv(ruta)
        if muestra:
            df = df.sample(fraction=muestra, seed=SEED)
        d = df.select(F.year(F.try_to_timestamp(F.col("Application Date"), F.lit("yyyy-MM-dd"))).alias("anio"),
                      F.col("State").alias("estado"),
                      F.col("Amount Requested").try_cast("double").alias("importe"),
                      F.col("Risk_Score").try_cast("double").alias("tipo"),
                      (F.regexp_replace("Debt-To-Income Ratio", "%", "").try_cast("double") > 40)
                      .cast("int").alias("malo"))
        return d.filter(F.col("anio").isNotNull()), "estado"
    if formato == "parquet_limpio":
        df = spark.read.parquet(ruta)
        if muestra:
            df = df.sample(fraction=muestra, seed=SEED)
        return df.select(F.col("issue_year").alias("anio"), "grade", F.col("loan_amnt").alias("importe"),
                         F.col("int_rate").alias("tipo"), F.col("label").alias("malo")), "grade"
    if formato == "parquet_crudo":
        df = spark.read.parquet(*(ficheros or [ruta]))      # el Parquet crudo ya está muestreado
    else:
        df = leer_csv_aceptados(spark, L, ruta)
        if muestra:
            df = df.sample(fraction=muestra, seed=SEED)
    d = df.select(F.year(L.mes_anio_a_fecha(F.col("issue_d"))).alias("anio"), F.trim("grade").alias("grade"),
                  F.trim("loan_amnt").try_cast("double").alias("importe"),
                  F.regexp_replace(F.trim("int_rate"), "%", "").try_cast("double").alias("tipo"),
                  F.trim("loan_status").isin(L.ESTADOS_IMPAGO).cast("int").alias("malo"))
    return d.filter(F.col("anio").isNotNull()), "grade"


def trabajo_modelo(spark, ruta, meta, nombre, muestra, particiones):
    """E3: Pipeline de 04_modelos.py ajustado con el train + modelo con pesos + AUC en test."""
    from pyspark import StorageLevel
    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    from pyspark.sql import functions as F
    M = cargar_modulo("04_modelos.py", "modelos04")
    cat, num = meta["categoricas"], meta["numericas"]
    imputar = meta.get("nulos_permitidos", ["mths_since_recent_bc"])
    df = spark.read.parquet(ruta).select("id", "label", *cat, *num)
    if muestra:
        df = df.sample(fraction=muestra, seed=SEED)
    fases = {}
    t = time.time()
    # Los ficheros del Parquet limpio son desiguales (de 2 a 11 MB): se reparten por hash de id en
    # 'particiones' bloques equilibrados (deterministas, así la partición 80/20 es la misma para todo p).
    # A diferencia de 04_modelos.py, train y test se cachean antes de ajustar el Pipeline: randomSplit
    # ordena cada partición en cada pasada y el Pipeline recorre el train unas diez veces.
    base = df.withColumn("label", F.col("label").cast("double")).repartition(particiones, "id").drop("id")
    train_raw, test_raw = base.randomSplit([0.8, 0.2], seed=SEED)
    train_raw = train_raw.persist(StorageLevel.MEMORY_AND_DISK)
    test_raw = test_raw.persist(StorageLevel.MEMORY_AND_DISK)
    tasa = train_raw.agg(F.avg("label")).first()[0]
    test_raw.count()
    fases["lectura_y_particion"] = round(time.time() - t, 2)
    t = time.time()
    prep = M.preparacion(cat, num, [c for c in cat if c != "grade"], imputar).fit(train_raw)
    train = (M.con_pesos(prep.transform(train_raw), tasa).select("label", "peso", "f_arbol", "f_lr")
             .persist(StorageLevel.MEMORY_AND_DISK))
    test = prep.transform(test_raw).select("label", "f_arbol", "f_lr").persist(StorageLevel.MEMORY_AND_DISK)
    n_tr = train.count()
    test.count()
    train_raw.unpersist()
    test_raw.unpersist()
    fases["preparacion"] = round(time.time() - t, 2)
    t = time.time()
    modelo = M.crear_modelo("LogisticRegression" if nombre == "LR" else "GBT", pesos=True)
    for k, v in PARAMS_E3[nombre].items():
        modelo = modelo.setParams(**{k: v})
    ajustado = modelo.fit(train)
    fases["entrenamiento"] = round(time.time() - t, 2)
    t = time.time()
    ev = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability", metricName="areaUnderROC")
    auc = ev.evaluate(ajustado.transform(test))
    fases["evaluacion"] = round(time.time() - t, 2)
    train.unpersist()
    test.unpersist()
    return n_tr, round(auc, 4), fases


def ejecutar_worker(spec):
    """Ejecuta una medición y escribe el resultado en una línea de stdout."""
    exp, formato, cores = spec["experimento"], spec["formato"], spec["cores"]
    rutas, muestra = spec["rutas"], spec.get("muestra")
    L = cargar_modulo("02_limpieza.py", "limpieza02")   # esquema y constantes (sin ejecutar su main)
    spark = crear_spark(cores, spec["mem"], spec["particiones"])
    # trabajo trivial fuera del tiempo: inicialización perezosa del motor SQL y de la generación de código
    from pyspark.sql import functions as F
    spark.range(100000).groupBy((F.col("id") % 7).alias("k")).agg(F.sum("id")).collect()
    t0 = time.time()
    salida = {"filas": None, "bytes": None, "resultado": None, "fases": {}}
    if exp == "PREP":
        # conversión única CSV -> Parquet crudo (mismo contenido, todo texto) para E2 y E4
        df = leer_csv_aceptados(spark, L, rutas["csv"])
        if muestra:
            df = df.sample(fraction=muestra, seed=SEED)
        df.write.mode("overwrite").parquet(rutas["parquet_crudo"])
        segundos = time.time() - t0
        salida["filas"] = spark.read.parquet(rutas["parquet_crudo"]).count()
        salida["bytes"] = tamano(rutas["parquet_crudo"])
    elif exp == "E1":
        destino = os.path.join(rutas["tmp"], f"tmp_etl_{os.getpid()}.parquet")
        trabajo_etl(spark, L, rutas["csv"], destino, muestra)
        segundos = time.time() - t0
        salida["filas"] = spark.read.parquet(destino).count()     # desde los metadatos, fuera del tiempo
        salida["bytes"] = tamano(rutas["csv"])
        salida["fases"]["bytes_parquet"] = tamano(destino)
        spark.stop()
        borrar(destino)
        spark = None
    elif exp in ("E2", "E4"):
        ficheros = None
        if formato == "parquet_crudo":
            todos = ficheros_parquet(rutas["parquet_crudo"])
            v = spec.get("volumen", 1)
            if v <= 1:
                ficheros = todos[:max(1, round(v * len(todos)))]
            else:   # se repite la lista de ficheros: Spark los lee las veces que aparecen
                ficheros = todos * int(round(v))
            salida["bytes"] = sum(os.path.getsize(f) for f in ficheros)
        else:
            salida["bytes"] = tamano(rutas[formato])
        d, clave = datos_consulta(spark, L, formato, rutas[formato], muestra, ficheros)
        salida["filas"], salida["resultado"] = consulta(d, clave)
        segundos = time.time() - t0
    elif exp == "E3":
        with open(spec["meta"], encoding="utf-8") as f:
            meta = json.load(f)
        salida["filas"], salida["resultado"], salida["fases"] = trabajo_modelo(
            spark, rutas["parquet_limpio"], meta, formato, muestra, spec["particiones"])
        segundos = time.time() - t0
        salida["bytes"] = tamano(rutas["parquet_limpio"])
    else:
        raise ValueError(exp)
    if spark is not None:
        spark.stop()
    salida["segundos"] = round(segundos, 3)
    print(MARCA + json.dumps(salida), flush=True)


# ---------------------------------------------------------------------------
# Modo principal: plan, ejecución en subprocesos, guardado incremental
# ---------------------------------------------------------------------------
def info_equipo():
    info = {"sistema": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
            "nucleos_logicos": os.cpu_count(), "procesador": platform.processor()}
    try:
        if sys.platform == "win32":
            out = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                 capture_output=True, text=True, timeout=20).stdout.strip()
            if out:
                info["procesador"] = out
        elif os.path.exists("/proc/cpuinfo"):
            for linea in open("/proc/cpuinfo"):
                if linea.startswith("model name"):
                    info["procesador"] = linea.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    try:
        import psutil
        info["nucleos_fisicos"] = psutil.cpu_count(logical=False)
        info["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except ImportError:
        pass
    try:
        import pyspark
        info["spark"] = pyspark.__version__
    except ImportError:
        pass
    return info


def clave(m):
    return (m["experimento"], m["formato"], float(m["volumen"]), int(m["cores"]), int(m["rep"]))


def construir_plan(args, cores, reps, calentar):
    """Lista ordenada de mediciones: (experimento, formato, volumen, cores, rep). rep 0 = calentamiento."""
    grupos = []
    if "E1" in args.experimentos:
        grupos.append(("E1", "csv", 1.0, cores))
    if "E2" in args.experimentos:
        grupos += [("E2", f, 1.0, cores) for f in args.formatos]
    if "E3" in args.experimentos:
        grupos += [("E3", m, 1.0, cores) for m in args.modelos]
    if "E4" in args.experimentos:
        grupos += [("E4", "parquet_crudo", float(v), [max(cores)]) for v in sorted(args.volumenes)]
    plan = []
    for exp, formato, vol, lista in grupos:
        if calentar and not (exp == "E4" and plan and plan[-1][0] == "E4"):
            plan.append((exp, formato, vol, max(lista), 0))      # un calentamiento por grupo (E4: uno solo)
        for rep in range(1, reps + 1):
            for c in lista:
                plan.append((exp, formato, vol, c, rep))
    return plan


def estimar(plan):
    total = 0.0
    for exp, formato, vol, c, _ in plan:
        t1, f = REF.get((exp, formato), (30, 0.3))
        if exp == "E4":
            t1 *= vol
        total += t1 * (f + (1 - f) / c) + ARRANQUE_S
    return total


def guardar(datos, ruta_json, ruta_csv):
    tmp = ruta_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False)
    os.replace(tmp, ruta_json)
    cab = ["experimento", "formato", "cores", "rep", "segundos", "filas", "bytes",
           "volumen", "calentamiento", "segundos_proceso", "resultado"]
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cab)
        for m in datos["mediciones"]:
            if "error" not in m:
                w.writerow([m.get(k, "") for k in cab])


def medir(spec, timeout):
    env = dict(os.environ)
    env.pop("PYSPARK_SUBMIT_ARGS", None)
    t = time.time()
    try:
        out = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", json.dumps(spec)],
                             cwd=BASE, env=env, capture_output=True, text=True, encoding="utf-8",
                             errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, f"tiempo agotado ({timeout} s)"
    proceso = time.time() - t
    linea = [l for l in out.stdout.splitlines() if l.startswith(MARCA)]
    if out.returncode != 0 or not linea:
        return None, (out.stdout[-1500:] + "\n" + out.stderr[-3000:]).strip()
    r = json.loads(linea[-1][len(MARCA):])
    r["segundos_proceso"] = round(proceso, 3)
    return r, None


def llamar_graficas(resultados):
    script = os.path.join(BASE, "06_graficas_escalabilidad.py")
    if not os.path.exists(script):
        print(f"Aviso: no existe {script}; no se generan tablas ni figuras")
        return
    subprocess.run([sys.executable, script, "--resultados", resultados], cwd=BASE, check=False)


def main():
    args = parse_args()
    if args.worker:
        ejecutar_worker(json.loads(args.worker))
        return

    resultados = args.resultados or os.path.join(BASE, "resultados" if args.muestra is None else "resultados_muestra")
    os.makedirs(resultados, exist_ok=True)
    if args.solo_graficas:
        llamar_graficas(resultados)
        return
    assert args.muestra is None or 0 < args.muestra < 1, "--muestra debe ser una fracción entre 0 y 1"

    cores = args.cores or ([1, 4, 16] if args.rapido else [1, 2, 4, 8, 16])
    cores = sorted(set(cores))
    reps = args.reps or (1 if args.rapido else 3)
    calentar = not args.sin_calentamiento
    datos_dir = os.path.abspath(args.datos or os.path.join(BASE, "data"))
    rutas = rutas_datos(datos_dir, args.muestra)
    meta = os.path.join(resultados, "columnas_finales.json")
    if not os.path.exists(meta):
        meta = os.path.join(BASE, "resultados", "columnas_finales.json")

    # entradas disponibles: se omite lo que falte (con aviso), salvo lo imprescindible
    faltan = []
    if not os.path.exists(rutas["csv"]) and ("E1" in args.experimentos or "csv" in args.formatos
                                             or "parquet_crudo" in args.formatos or "E4" in args.experimentos):
        sys.exit(f"No existe {rutas['csv']}")
    for f in list(args.formatos) if "E2" in args.experimentos else []:
        if f in ("csv_gz", "csv_rechazados", "parquet_limpio") and not os.path.exists(rutas[f]):
            faltan.append(f"{f} ({rutas[f]})")
            args.formatos.remove(f)
    if "E3" in args.experimentos and not (os.path.exists(rutas["parquet_limpio"]) and os.path.exists(meta)):
        sys.exit("E3 necesita data/loans_clean.parquet y resultados/columnas_finales.json: ejecuta antes 02_limpieza.py")
    for f in faltan:
        print(f"Aviso: no existe la entrada de {f}; se omite")

    plan = construir_plan(args, cores, reps, calentar)
    print(f"Plan: {len(plan)} mediciones | experimentos {' '.join(args.experimentos)} | cores {cores} | "
          f"{reps} repeticiones{' + calentamiento' if calentar else ''} | particiones {args.particiones} | "
          f"driver {args.mem}" + (f" | muestra {args.muestra:g}" if args.muestra else ""))
    est = estimar(plan)
    print(f"Duración estimada (orientativa, portátil de 16 hilos): {est / 60:.0f} min")
    if args.estimar:
        for p in plan:
            print("  ", p)
        return

    ruta_json = os.path.join(resultados, "escalabilidad.json")
    ruta_csv = os.path.join(resultados, "escalabilidad.csv")
    if os.path.exists(ruta_json) and args.reanudar:
        with open(ruta_json, encoding="utf-8") as f:
            datos = json.load(f)
        print(f"Reanudando: {sum('error' not in m for m in datos['mediciones'])} mediciones ya guardadas")
    else:
        if os.path.exists(ruta_json):     # no se pierde una ejecución anterior
            copia = ruta_json.replace(".json", f"_anterior_{datetime.now():%Y%m%d_%H%M%S}.json")
            os.replace(ruta_json, copia)
            print(f"La ejecución anterior se ha guardado en {copia}")
        datos = {"equipo": info_equipo(), "configuracion": {}, "preparacion": {}, "mediciones": []}
    datos["configuracion"] = {"cores": cores, "reps": reps, "calentamiento": calentar,
                              "particiones": args.particiones, "mem": args.mem, "muestra": args.muestra,
                              "experimentos": args.experimentos, "formatos_e2": args.formatos,
                              "modelos_e3": args.modelos, "params_e3": PARAMS_E3,
                              "volumenes_e4": sorted(args.volumenes),
                              "actualizado": datetime.now().isoformat(timespec="seconds")}
    hechas = {clave(m) for m in datos["mediciones"] if "error" not in m}
    datos["mediciones"] = [m for m in datos["mediciones"] if "error" not in m]   # los fallos se reintentan
    base_spec = {"rutas": rutas, "muestra": args.muestra, "mem": args.mem, "particiones": args.particiones,
                 "meta": meta}

    # conversión única al Parquet crudo (E2 parquet_crudo y E4)
    necesita_crudo = ("E2" in args.experimentos and "parquet_crudo" in args.formatos) or "E4" in args.experimentos
    if necesita_crudo and not ficheros_parquet(rutas["parquet_crudo"]):
        os.makedirs(rutas["tmp"], exist_ok=True)
        print(f"Preparación: convirtiendo el CSV a Parquet crudo ({rutas['parquet_crudo']}) con {max(cores)} cores...")
        r, err = medir({**base_spec, "experimento": "PREP", "formato": "parquet_crudo", "cores": max(cores)},
                       args.timeout)
        if err:
            sys.exit(f"Fallo al crear el Parquet crudo:\n{err}")
        datos["preparacion"]["parquet_crudo"] = {**r, "cores": max(cores), "bytes_csv": tamano(rutas["csv"])}
        print(f"  {r['filas']:,} filas, {r['bytes'] / 1e6:.0f} MB en {r['segundos']:.1f} s")
        guardar(datos, ruta_json, ruta_csv)

    os.makedirs(rutas["tmp"], exist_ok=True)     # carpeta temporal de E1
    t_inicio = time.time()
    pendientes = [p for p in plan if (p[0], p[1], p[2], p[3], p[4]) not in hechas]
    print(f"Pendientes: {len(pendientes)} de {len(plan)}\n")
    fallos = 0
    for i, (exp, formato, vol, c, rep) in enumerate(pendientes, 1):
        spec = {**base_spec, "experimento": exp, "formato": formato, "volumen": vol, "cores": c}
        etiqueta = f"{exp} {formato}" + (f" x{vol:g}" if exp == "E4" else "")
        r, err = medir(spec, args.timeout)
        m = {"experimento": exp, "nombre": NOMBRE_EXP[exp], "formato": formato, "volumen": vol, "cores": c,
             "rep": rep, "calentamiento": rep == 0, "fecha": datetime.now().isoformat(timespec="seconds")}
        transcurrido = (time.time() - t_inicio) / 60
        if err:
            fallos += 1
            m["error"] = err[-2000:]
            print(f"[{i}/{len(pendientes)}] {etiqueta:<26} {c:>2} cores rep {rep}: FALLO\n{err[-1500:]}\n")
        else:
            m.update({k: r[k] for k in ("segundos", "segundos_proceso", "filas", "bytes", "resultado", "fases")})
            print(f"[{i}/{len(pendientes)}] {etiqueta:<26} {c:>2} cores "
                  f"{'calentamiento' if rep == 0 else f'rep {rep}':<13} {r['segundos']:8.1f} s "
                  f"(proceso {r['segundos_proceso']:6.1f} s)  filas={r['filas']:,}  "
                  f"[{transcurrido:.1f} min]", flush=True)
        datos["mediciones"].append(m)
        guardar(datos, ruta_json, ruta_csv)

    print(f"\nMediciones terminadas en {(time.time() - t_inicio) / 60:.1f} min ({fallos} fallos). "
          f"Resultados en {ruta_json} y {ruta_csv}")
    if fallos:
        print("Las mediciones fallidas se repiten con --reanudar.")
    if not args.sin_graficas:
        llamar_graficas(resultados)


if __name__ == "__main__":
    main()
