"""
02_limpieza.py
Limpieza de los préstamos APROBADOS de Lending Club (2007 a 2018Q4) para entrenar
clasificadores SparkML que predigan, en el momento de la solicitud, si un préstamo
entrará en impago durante sus dos primeros años.

Etiqueta (impago a horizonte fijo de 24 meses, misma regla que el notebook):
    label = 1 -> estado de impago (Charged Off, Default, Does not meet the credit
                 policy. Status:Charged Off o Late (31-120 days)) y el impago ocurre
                 antes del mes 24 desde la emisión
    label = 0 -> resto (pagados, al corriente, retrasos leves o impagos posteriores)
  El mes del impago se estima como min(meses hasta el último pago, cuotas pagadas),
  con last_pymnt_d, total_rec_prncp y total_rec_int, que se leen SOLO como auxiliares
  y se eliminan justo después. Entran todos los estados, pero solo los préstamos
  emitidos al menos 24 + 4 meses (horizonte + margen de maduración) antes de la
  fecha de corte, que se calcula de los datos (máximo de last_pymnt_d, 2019-03).

Qué hace, en orden (cada paso queda registrado en resultados/recuentos_limpieza.csv):
  1. Lee el CSV con un esquema DECLARADO (StructType). Todas las columnas se leen
     como StringType a propósito: el fichero mezcla filas resumen sin datos, textos
     como " 36 months" o "10+ years" y fechas "Mon-YYYY". Leer como texto y convertir
     después con try_cast permite CONTAR cada conversión fallida (un cast normal en
     Spark devolvería null sin avisar, o lanzaría una excepción con ANSI activado).
  2. Elimina las filas basura (id no numérico: líneas "Total amount funded...").
  3. Elimina las columnas con fuga de información, identificadores, texto libre,
     columnas con demasiados nulos y redundantes (tabla en decision_columnas.csv),
     salvo las 3 auxiliares de la etiqueta.
  4. Convierte tipos, comprueba con assert que ningún cast ha fallado en silencio,
     crea la etiqueta a 24 meses y elimina las auxiliares.
  5. Aplica las reglas de filas (sin bloque de buró, dti/ingresos imposibles...),
     escribe la tabla de censura por año (censura_por_anio.csv) y se queda con los
     préstamos emitidos hasta la fecha máxima de emisión (2016-11).
  6. Imputa los nulos que tienen un significado claro (constantes; ver informe).
     mths_since_recent_bc NO se imputa aquí: queda nula en el Parquet y la imputa un
     Imputer (mediana) dentro del Pipeline de 04_modelos.py, ajustado con el train
     de cada experimento.
  7. Valida con assert rangos de negocio, ausencia de nulos en features (salvo la
     anterior) y sanidad de la etiqueta (tasa global, tasa por grade y número de filas).
  8. Escribe data/loans_clean.parquet con issue_d como fecha e issue_year para la
     partición temporal (experimento C: train 2012-2015, test 2016) y las categóricas
     como texto limpio para StringIndexer/OneHotEncoder, además de columnas_finales.json
     y etiqueta_resumen.json.

Uso (desde la carpeta Semana 10):
    python 02_limpieza.py                    -> local[*], datos completos
    python 02_limpieza.py --cores 8          -> local[8]
    python 02_limpieza.py --muestra 0.03     -> prueba con un 3 % aleatorio (seed 42, igual
                                                que MUESTRA = 0.03 en el notebook); escribe en
                                                resultados_muestra/ y en
                                                data/loans_clean_muestra_0.03.parquet
    python 02_limpieza.py --muestra 200000   -> prueba con las primeras N filas (N >= 1)
  Con muestra se relajan los asserts de tamaño y de monotonía por grade, no los de calidad.

Nota Windows: escribir Parquet necesita winutils.exe y hadoop.dll de Hadoop 3
en %HADOOP_HOME%\\bin (igual que cualquier escritura de Spark en Windows).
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
SEED = 42

ANIO_FIN_TRAIN = 2015   # experimento C: train 2012-2015, test 2016

# Etiqueta: impago en los primeros HORIZONTE_MESES meses desde la emisión
HORIZONTE_MESES, MARGEN_MESES = 24, 4
ESTADOS_IMPAGO = ["Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off",
                  "Late (31-120 days)"]
ESTADOS_IMPAGO_TERMINADOS = ESTADOS_IMPAGO[:3]   # impagos definitivos (tasa "entre terminados")
# Estados con resultado definitivo (tabla de censura por año)
ESTADOS_TERMINADOS = ["Fully Paid", "Charged Off", "Default",
                      "Does not meet the credit policy. Status:Fully Paid",
                      "Does not meet the credit policy. Status:Charged Off"]
AUX_ETIQUETA = ["last_pymnt_d", "total_rec_prncp", "total_rec_int"]   # solo para fechar el impago
FILAS_ESPERADAS = 1_215_056   # datos completos, validado de forma independiente con DuckDB (12,77 %)
IMPUTAR_EN_PIPELINE = ["mths_since_recent_bc"]   # mediana con Imputer en 04_modelos.py

# =============================================================================
# 1. ESQUEMA DECLARADO Y DECISIÓN POR COLUMNA
#    (columna, decisión, motivo). El orden es el del CSV: el esquema se construye
#    a partir de esta lista, así que esquema y decisiones no pueden desincronizarse.
#
#    Decisiones:
#      num        -> feature numérica (se convierte a double)
#      cat        -> feature categórica (texto limpio, para StringIndexer)
#      etiqueta   -> origen de la etiqueta
#      fecha      -> se conserva como fecha, NO es feature (partición temporal)
#      auxiliar   -> se usa para derivar/limpiar otra columna y luego se descarta
#      id         -> identificador que se conserva para trazabilidad (no feature)
#      fuga       -> se conoce después de la concesión o depende del resultado
#                    (last_pymnt_d, total_rec_prncp y total_rec_int se leen solo
#                    para fechar el impago de la etiqueta y se eliminan después)
#      eliminar   -> identificador, texto libre, constante, redundante o con nulos
# =============================================================================
COLUMNAS = [
    ("id", "id", "identificador del préstamo; solo trazabilidad y detección de filas basura"),
    ("member_id", "eliminar", "100 % nulo"),
    ("loan_amnt", "num", "importe solicitado, conocido en la solicitud"),
    ("funded_amnt", "eliminar", "redundante con loan_amnt (difiere en 0,15 % de filas)"),
    ("funded_amnt_inv", "eliminar", "parte financiada por inversores: lado inversor, redundante"),
    ("term", "num", "texto ' 36 months' -> term_months (36/60)"),
    ("int_rate", "num", "tipo asignado por LC al conceder, antes del resultado (válido, documentado)"),
    ("installment", "num", "cuota mensual, fijada al conceder"),
    ("grade", "cat", "nota de riesgo asignada por LC al conceder (válida, documentada)"),
    ("sub_grade", "cat", "subnota asignada por LC al conceder (válida, documentada)"),
    ("emp_title", "eliminar", "texto libre (>500.000 valores distintos)"),
    ("emp_length", "num", "texto '10+ years' -> emp_length_years + emp_length_desconocida"),
    ("home_ownership", "cat", "situación de vivienda declarada"),
    ("annual_inc", "num", "ingresos declarados (en Joint App se usa annual_inc_joint)"),
    ("verification_status", "cat", "verificación de ingresos en la solicitud"),
    ("issue_d", "fecha", "fecha de emisión: partición temporal, no es feature"),
    ("loan_status", "etiqueta", "resultado del préstamo: origen de la etiqueta"),
    ("pymnt_plan", "fuga", "plan de pagos posterior; además constante 'n' en terminados"),
    ("url", "eliminar", "URL con el id"),
    ("desc", "eliminar", "texto libre, 90 % nulo en terminados"),
    ("purpose", "cat", "finalidad del préstamo"),
    ("title", "eliminar", "texto libre (>60.000 distintos), duplica purpose"),
    ("zip_code", "eliminar", "código postal truncado '123xx'; alta cardinalidad, addr_state lo resume"),
    ("addr_state", "cat", "estado de residencia"),
    ("dti", "num", "ratio deuda/ingresos (en Joint App se usa dti_joint)"),
    ("delinq_2yrs", "num", "morosidades 30+ días en 2 años previos (buró)"),
    ("earliest_cr_line", "auxiliar", "'Mon-YYYY' -> credit_hist_months (meses de historial)"),
    ("fico_range_low", "auxiliar", "-> fico_score = media del rango"),
    ("fico_range_high", "auxiliar", "-> fico_score; high = low + 4 siempre (redundante)"),
    ("inq_last_6mths", "num", "consultas de crédito en 6 meses (buró)"),
    ("mths_since_last_delinq", "eliminar", ">50 % nulos (nulo = nunca); lo cubren delinq_2yrs y pct_tl_nvr_dlq"),
    ("mths_since_last_record", "eliminar", "83 % nulos; lo cubre pub_rec"),
    ("open_acc", "num", "líneas de crédito abiertas (buró)"),
    ("pub_rec", "num", "registros públicos negativos (buró)"),
    ("revol_bal", "num", "saldo revolving (buró)"),
    ("revol_util", "num", "% uso revolving; se limpia '%' si aparece"),
    ("total_acc", "num", "líneas de crédito totales (buró)"),
    ("initial_list_status", "cat", "mercado inicial w/f, decidido al conceder"),
    ("out_prncp", "fuga", "principal pendiente: posterior a la concesión"),
    ("out_prncp_inv", "fuga", "principal pendiente inversores: posterior"),
    ("total_pymnt", "fuga", "total pagado: posterior"),
    ("total_pymnt_inv", "fuga", "total pagado a inversores: posterior"),
    ("total_rec_prncp", "fuga", "principal recibido: posterior; solo auxiliar para fechar el impago en la etiqueta"),
    ("total_rec_int", "fuga", "intereses recibidos: posterior; solo auxiliar para fechar el impago en la etiqueta"),
    ("total_rec_late_fee", "fuga", "recargos por retraso: posterior"),
    ("recoveries", "fuga", "recobros tras el impago: solo existen si hay impago"),
    ("collection_recovery_fee", "fuga", "comisión de recobro: solo si hay impago"),
    ("last_pymnt_d", "fuga", "fecha del último pago: posterior; solo auxiliar para fechar el impago y la fecha de corte"),
    ("last_pymnt_amnt", "fuga", "importe del último pago: posterior"),
    ("next_pymnt_d", "fuga", "próximo pago: posterior (99,8 % nulo en terminados)"),
    ("last_credit_pull_d", "fuga", "última consulta de crédito de LC: posterior"),
    ("last_fico_range_high", "fuga", "FICO más reciente: posterior y muy ligado al impago"),
    ("last_fico_range_low", "fuga", "FICO más reciente: posterior y muy ligado al impago"),
    ("collections_12_mths_ex_med", "num", "cobros 12 meses excl. médicos (buró)"),
    ("mths_since_last_major_derog", "eliminar", "74 % nulos"),
    ("policy_code", "eliminar", "constante (1.0)"),
    ("application_type", "cat", "Individual / Joint App"),
    ("annual_inc_joint", "auxiliar", "sustituye annual_inc en Joint App y se descarta (98 % nulo)"),
    ("dti_joint", "auxiliar", "sustituye dti en Joint App y se descarta (98 % nulo)"),
    ("verification_status_joint", "eliminar", "98 % nulo (solo Joint App)"),
    ("acc_now_delinq", "num", "cuentas morosas ahora (buró)"),
    ("tot_coll_amt", "num", "importe total en cobro (buró)"),
    ("tot_cur_bal", "num", "saldo total actual (buró); su nulo marca préstamos 2007-2012 sin bloque de buró"),
    ("open_acc_6m", "eliminar", "60 % nulo: solo existe desde finales de 2015"),
    ("open_act_il", "eliminar", "60 % nulo: solo desde finales de 2015"),
    ("open_il_12m", "eliminar", "60 % nulo: solo desde finales de 2015"),
    ("open_il_24m", "eliminar", "60 % nulo: solo desde finales de 2015"),
    ("mths_since_rcnt_il", "eliminar", "61 % nulo: solo desde finales de 2015"),
    ("total_bal_il", "eliminar", "60 % nulo: solo desde finales de 2015"),
    ("il_util", "eliminar", "66 % nulo: solo desde finales de 2015"),
    ("open_rv_12m", "eliminar", "60 % nulo: solo desde finales de 2015"),
    ("open_rv_24m", "eliminar", "60 % nulo: solo desde finales de 2015"),
    ("max_bal_bc", "eliminar", "60 % nulo: solo desde finales de 2015"),
    ("all_util", "eliminar", "60 % nulo: solo desde finales de 2015"),
    ("total_rev_hi_lim", "num", "límite revolving total (buró)"),
    ("inq_fi", "eliminar", "60 % nulo: solo desde finales de 2015"),
    ("total_cu_tl", "eliminar", "60 % nulo: solo desde finales de 2015"),
    ("inq_last_12m", "eliminar", "60 % nulo: solo desde finales de 2015"),
    ("acc_open_past_24mths", "num", "cuentas abiertas en 24 meses (buró)"),
    ("avg_cur_bal", "num", "saldo medio por cuenta (buró)"),
    ("bc_open_to_buy", "num", "crédito disponible en tarjetas (buró); nulo = sin tarjeta -> 0"),
    ("bc_util", "num", "% uso de tarjetas (buró); nulo = sin límite de tarjeta -> 0"),
    ("chargeoff_within_12_mths", "num", "fallidos en 12 meses (buró)"),
    ("delinq_amnt", "num", "importe moroso (buró)"),
    ("mo_sin_old_il_acct", "num", "meses desde la cuenta a plazos más antigua; nulo = sin cuentas a plazos -> 0"),
    ("mo_sin_old_rev_tl_op", "num", "meses desde la cuenta revolving más antigua (buró)"),
    ("mo_sin_rcnt_rev_tl_op", "num", "meses desde la cuenta revolving más reciente (buró)"),
    ("mo_sin_rcnt_tl", "num", "meses desde la cuenta más reciente (buró)"),
    ("mort_acc", "num", "hipotecas (buró)"),
    ("mths_since_recent_bc", "num", "meses desde la tarjeta más reciente; nulo -> mediana del train (Imputer en el Pipeline)"),
    ("mths_since_recent_bc_dlq", "eliminar", "76 % nulos"),
    ("mths_since_recent_inq", "num", "meses desde la última consulta; nulo = ninguna en 24 meses -> 25"),
    ("mths_since_recent_revol_delinq", "eliminar", "67 % nulos"),
    ("num_accts_ever_120_pd", "num", "cuentas alguna vez 120+ días de retraso (buró)"),
    ("num_actv_bc_tl", "num", "tarjetas activas (buró)"),
    ("num_actv_rev_tl", "num", "revolving activas (buró)"),
    ("num_bc_sats", "num", "tarjetas al corriente (buró)"),
    ("num_bc_tl", "num", "tarjetas totales (buró)"),
    ("num_il_tl", "num", "cuentas a plazos (buró)"),
    ("num_op_rev_tl", "num", "revolving abiertas (buró)"),
    ("num_rev_accts", "num", "cuentas revolving (buró)"),
    ("num_rev_tl_bal_gt_0", "num", "revolving con saldo (buró)"),
    ("num_sats", "num", "cuentas al corriente (buró)"),
    ("num_tl_120dpd_2m", "num", "cuentas 120+ días en 2 meses (buró); nulo -> 0 (moda, 99,9 %)"),
    ("num_tl_30dpd", "num", "cuentas 30 días de retraso (buró)"),
    ("num_tl_90g_dpd_24m", "num", "cuentas 90+ días en 24 meses (buró)"),
    ("num_tl_op_past_12m", "num", "cuentas abiertas en 12 meses (buró)"),
    ("pct_tl_nvr_dlq", "num", "% cuentas nunca morosas (buró)"),
    ("percent_bc_gt_75", "num", "% tarjetas por encima del 75 % de uso; nulo = sin tarjeta -> 0"),
    ("pub_rec_bankruptcies", "num", "quiebras (buró)"),
    ("tax_liens", "num", "embargos fiscales (buró)"),
    ("tot_hi_cred_lim", "num", "límite total de crédito (buró)"),
    ("total_bal_ex_mort", "num", "saldo total sin hipoteca (buró)"),
    ("total_bc_limit", "num", "límite total de tarjetas (buró)"),
    ("total_il_high_credit_limit", "num", "límite total a plazos (buró)"),
    ("revol_bal_joint", "eliminar", "co-solicitante: 98,6 % nulo"),
    ("sec_app_fico_range_low", "eliminar", "co-solicitante: 98,6 % nulo"),
    ("sec_app_fico_range_high", "eliminar", "co-solicitante: 98,6 % nulo"),
    ("sec_app_earliest_cr_line", "eliminar", "co-solicitante: 98,6 % nulo"),
    ("sec_app_inq_last_6mths", "eliminar", "co-solicitante: 98,6 % nulo"),
    ("sec_app_mort_acc", "eliminar", "co-solicitante: 98,6 % nulo"),
    ("sec_app_open_acc", "eliminar", "co-solicitante: 98,6 % nulo"),
    ("sec_app_revol_util", "eliminar", "co-solicitante: 98,6 % nulo"),
    ("sec_app_open_act_il", "eliminar", "co-solicitante: 98,6 % nulo"),
    ("sec_app_num_rev_accts", "eliminar", "co-solicitante: 98,6 % nulo"),
    ("sec_app_chargeoff_within_12_mths", "eliminar", "co-solicitante: 98,6 % nulo"),
    ("sec_app_collections_12_mths_ex_med", "eliminar", "co-solicitante: 98,6 % nulo"),
    ("sec_app_mths_since_last_major_derog", "eliminar", "co-solicitante: 99,5 % nulo"),
    ("hardship_flag", "fuga", "dificultades de pago: posterior a la concesión"),
    ("hardship_type", "fuga", "programa de dificultades: posterior"),
    ("hardship_reason", "fuga", "programa de dificultades: posterior"),
    ("hardship_status", "fuga", "programa de dificultades: posterior"),
    ("deferral_term", "fuga", "programa de dificultades: posterior"),
    ("hardship_amount", "fuga", "programa de dificultades: posterior"),
    ("hardship_start_date", "fuga", "programa de dificultades: posterior"),
    ("hardship_end_date", "fuga", "programa de dificultades: posterior"),
    ("payment_plan_start_date", "fuga", "programa de dificultades: posterior"),
    ("hardship_length", "fuga", "programa de dificultades: posterior"),
    ("hardship_dpd", "fuga", "programa de dificultades: posterior"),
    ("hardship_loan_status", "fuga", "programa de dificultades: posterior"),
    ("orig_projected_additional_accrued_interest", "fuga", "programa de dificultades: posterior"),
    ("hardship_payoff_balance_amount", "fuga", "programa de dificultades: posterior"),
    ("hardship_last_payment_amount", "fuga", "programa de dificultades: posterior"),
    ("disbursement_method", "eliminar", "DirectPay solo existe desde 2016: valor nunca visto en train (<=2015)"),
    ("debt_settlement_flag", "fuga", "acuerdo de deuda tras el impago"),
    ("debt_settlement_flag_date", "fuga", "acuerdo de deuda tras el impago"),
    ("settlement_status", "fuga", "acuerdo de deuda tras el impago"),
    ("settlement_date", "fuga", "acuerdo de deuda tras el impago"),
    ("settlement_amount", "fuga", "acuerdo de deuda tras el impago"),
    ("settlement_percentage", "fuga", "acuerdo de deuda tras el impago"),
    ("settlement_term", "fuga", "acuerdo de deuda tras el impago"),
]

# Esquema declarado: todo StringType (ver docstring) y convertido después.
ESQUEMA = StructType([StructField(c, StringType(), True) for c, _, _ in COLUMNAS])

# Columnas numéricas que vienen como número limpio en texto (cast directo), más las
# auxiliares numéricas (fico, joint y las dos de la etiqueta)
NUM_DIRECTAS = [c for c, d, _ in COLUMNAS
                if d == "num" and c not in ("term", "emp_length", "int_rate", "revol_util")]
NUM_DIRECTAS += ["fico_range_low", "fico_range_high", "annual_inc_joint", "dti_joint",
                 "total_rec_prncp", "total_rec_int"]

# Columnas con pocos nulos residuales (<0,02 %) tras quitar 2007-2012: se eliminan filas
NULOS_RESIDUALES_ELIMINAR_FILA = ["inq_last_6mths", "avg_cur_bal", "mo_sin_old_rev_tl_op",
                                  "mo_sin_rcnt_rev_tl_op", "num_rev_accts", "pct_tl_nvr_dlq"]

CATEGORICAS = ["grade", "sub_grade", "home_ownership", "verification_status", "purpose",
               "addr_state", "application_type", "initial_list_status"]

NUMERICAS = (
    ["loan_amnt", "term_months", "int_rate", "installment", "emp_length_years",
     "emp_length_desconocida", "annual_inc", "dti", "fico_score", "credit_hist_months"]
    + [c for c, d, _ in COLUMNAS if d == "num"
       and c not in ("loan_amnt", "term", "int_rate", "installment", "emp_length",
                     "annual_inc", "dti")]
)

# Rangos de negocio que deben cumplirse tras la limpieza (min, max) inclusivos.
# Fuente: diccionario de LC y perfil del dato (ver informe, punto 4).
RANGOS = {
    "loan_amnt": (500, 40000),
    "term_months": (36, 60),
    "int_rate": (5.0, 31.0),
    "installment": (0.01, 2000),
    "emp_length_years": (0, 10),
    "emp_length_desconocida": (0, 1),
    "annual_inc": (0.01, None),
    "dti": (0, 100),
    "fico_score": (300, 850),
    "credit_hist_months": (0, 1200),
    "revol_util": (0, 150),
    "bc_util": (0, None),
    "pct_tl_nvr_dlq": (0, 100),
    "percent_bc_gt_75": (0, 100),
    "label": (0, 1),
}

# Coherencia de las listas de features con las decisiones de COLUMNAS. Se compara con lo
# que deriva el propio código, no con columnas_finales.json (que este script sobrescribe).
DERIVADAS = {"term_months", "emp_length_years", "emp_length_desconocida", "fico_score",
             "credit_hist_months"}
_esperadas = {c for c, d, _ in COLUMNAS if d in ("num", "cat") and c not in ("term", "emp_length")} | DERIVADAS
assert len(COLUMNAS) == 151, "el esquema declarado debe tener las 151 columnas del CSV"
assert set(CATEGORICAS) | set(NUMERICAS) == _esperadas, \
    "las listas de features no coinciden con las decisiones de COLUMNAS"
assert len(CATEGORICAS) == 8 and len(NUMERICAS) == 57 and len(set(NUMERICAS)) == 57, \
    "se esperaban 8 + 57 features"
assert not set(AUX_ETIQUETA) & (set(CATEGORICAS) | set(NUMERICAS)), \
    "una columna auxiliar de la etiqueta está entre las features"
assert all(d == "fuga" for c, d, _ in COLUMNAS if c in AUX_ETIQUETA), \
    "las auxiliares de la etiqueta deben estar marcadas como fuga"


def parse_args():
    p = argparse.ArgumentParser(description="Limpieza de préstamos aprobados (etiqueta a 24 meses)")
    p.add_argument("--cores", default="*", help="hilos de local[n] (por defecto *)")
    p.add_argument("--mem", default="10g", help="memoria del driver (por defecto 10g, como el notebook)")
    p.add_argument("--input", default=CSV_POR_DEFECTO, help="ruta del CSV")
    p.add_argument("--output", default=None,
                   help="ruta del Parquet de salida (por defecto data/loans_clean.parquet, o "
                        "data/loans_clean_muestra_<M>.parquet con --muestra)")
    p.add_argument("--resultados", default=None,
                   help="carpeta de resultados (por defecto resultados/, o resultados_muestra/ con --muestra)")
    p.add_argument("--muestra", type=float, default=None,
                   help="fracción < 1: muestra aleatoria (seed 42, como MUESTRA en el notebook); "
                        "N >= 1: solo las primeras N filas")
    return p.parse_args()


def escribir_csv(ruta, filas, cabecera):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecera)
        w.writerows(filas)


class Recuentos:
    """Registra filas tras cada paso y el motivo de cada descarte."""

    def __init__(self):
        self.pasos = []

    def anotar(self, paso, filas, motivo=""):
        anterior = self.pasos[-1]["filas"] if self.pasos else filas
        self.pasos.append({"paso": paso, "filas": filas,
                           "descartadas": anterior - filas, "motivo": motivo})
        print(f"  [{len(self.pasos):02d}] {paso:32s} filas={filas:>10,}  "
              f"descartadas={anterior - filas:>9,}  {motivo}")

    def guardar(self, carpeta):
        cab = ["paso", "filas", "descartadas", "motivo"]
        escribir_csv(os.path.join(carpeta, "recuentos_limpieza.csv"),
                     [[p[k] for k in cab] for p in self.pasos], cab)
        with open(os.path.join(carpeta, "recuentos_limpieza.json"), "w", encoding="utf-8") as f:
            json.dump(self.pasos, f, indent=2, ensure_ascii=False)


def mes_anio_a_fecha(col):
    """'Dec-2015' -> 2015-12-01. try_to_timestamp devuelve null si no encaja (sin excepción)."""
    return F.to_date(F.try_to_timestamp(F.trim(col), F.lit("MMM-yyyy")))


def etiqueta_muestra(m):
    """Texto de la muestra para el nombre del Parquet: 0.03 -> '0.03', 200000 -> '200000'."""
    return f"{m:g}" if m < 1 else str(int(m))


def main():
    args = parse_args()
    completo = args.muestra is None
    if completo:
        parquet = args.output or os.path.join(BASE, "data", "loans_clean.parquet")
        resultados = args.resultados or os.path.join(BASE, "resultados")
    else:
        assert args.muestra > 0, "--muestra debe ser una fracción (0, 1) o un número de filas >= 1"
        parquet = args.output or os.path.join(BASE, "data", f"loans_clean_muestra_{etiqueta_muestra(args.muestra)}.parquet")
        resultados = args.resultados or os.path.join(BASE, "resultados_muestra")
    os.makedirs(resultados, exist_ok=True)
    t0 = time.time()

    spark = (SparkSession.builder
             .master(f"local[{args.cores}]")
             .appName("LendingClub-02-limpieza")
             .config("spark.driver.memory", args.mem)
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.log.level", "ERROR")
             # el parser de fechas usa Locale.US por defecto ("Dec" se entiende igual en Windows en español)
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    rec = Recuentos()
    print(f"Resultados: {resultados}\nParquet:    {parquet}")

    # Tabla columna -> decisión -> motivo (para el informe)
    escribir_csv(os.path.join(resultados, "decision_columnas.csv"),
                 [list(t) for t in COLUMNAS], ["columna", "decision", "motivo"])

    # -------------------------------------------------------------------------
    # PASO 1. Lectura con esquema declarado
    # -------------------------------------------------------------------------
    # comprobación: la cabecera real coincide con el esquema declarado
    with open(args.input, "r", encoding="utf-8") as f:
        cabecera_real = next(csv.reader([f.readline()]))
    assert cabecera_real == [c for c, _, _ in COLUMNAS], "la cabecera del CSV no coincide con el esquema"

    df = (spark.read
          .option("header", "true")
          .option("quote", '"')
          .option("escape", '"')          # comillas dobles duplicadas dentro de campos (RFC 4180)
          .option("mode", "PERMISSIVE")
          .schema(ESQUEMA)
          .csv(args.input))
    texto_muestra = ""
    if not completo and args.muestra < 1:
        # mismo mecanismo que el notebook (sample sobre el CSV leído, seed 42)
        df = df.sample(fraction=args.muestra, seed=SEED)
        texto_muestra = f" (muestra {args.muestra:.0%})"
    elif not completo:
        df = df.limit(int(args.muestra))
        texto_muestra = f" (primeras {int(args.muestra):,} filas)"

    print("\nRecuentos de limpieza:")
    rec.anotar("filas leídas", df.count(), "CSV original sin cabecera" + texto_muestra)

    # -------------------------------------------------------------------------
    # PASO 2. Filas basura: líneas resumen con id no numérico y resto vacío
    # -------------------------------------------------------------------------
    df = df.filter(F.coalesce(F.col("id").rlike(r"^[0-9]+$"), F.lit(False)))
    rec.anotar("sin filas basura", df.count(), "id no numérico ('Total amount funded...')")

    # Todos los estados entran (si el préstamo es lo bastante antiguo, paso 5); la etiqueta
    # depende del estado y de la fecha del impago, que se calcula tras convertir los tipos
    estados = {r["loan_status"]: r["count"]
               for r in df.groupBy("loan_status").count().collect()}
    escribir_csv(os.path.join(resultados, "loan_status_filtrado.csv"),
                 [[k, v, "si", f"1 si impago antes del mes {HORIZONTE_MESES}" if k in ESTADOS_IMPAGO else "0"]
                  for k, v in sorted(estados.items(), key=lambda kv: -kv[1])],
                 ["loan_status", "n", "entra", "label"])

    # -------------------------------------------------------------------------
    # PASO 3. Selección de columnas (fuera fuga salvo las 3 auxiliares de la
    #         etiqueta, ids, texto libre, nulos, joint...)
    # -------------------------------------------------------------------------
    conservar = [c for c, d, _ in COLUMNAS if d in ("id", "num", "cat", "fecha", "auxiliar", "etiqueta")]
    df = df.select(*conservar, *AUX_ETIQUETA)

    # -------------------------------------------------------------------------
    # PASO 4. Conversión de tipos con comprobación de casts fallidos y etiqueta
    #   Para cada columna: (texto original no nulo) y (convertido nulo) -> fallo.
    #   Se usa try_cast/try_to_timestamp para que un fallo dé null y se pueda contar.
    # -------------------------------------------------------------------------
    t = {c: F.trim(F.col(c)) for c in df.columns}
    conv = {}
    for c in NUM_DIRECTAS:
        conv[c] = t[c].try_cast("double")
    # int_rate y revol_util: en otras versiones del dataset vienen como "13.99%"
    conv["int_rate"] = F.regexp_replace(t["int_rate"], "%", "").try_cast("double")
    conv["revol_util"] = F.regexp_replace(t["revol_util"], "%", "").try_cast("double")
    # term: " 36 months" -> 36
    conv["term_months"] = F.regexp_extract(t["term"], r"^(\d+)\s*months$", 1).try_cast("int")
    # emp_length: "< 1 year" -> 0, "1 year" -> 1, "2 years" -> 2, ..., "10+ years" -> 10, "n/a" -> nulo
    conv["emp_length_years"] = (
        F.when(t["emp_length"] == "< 1 year", F.lit(0))
         .when(t["emp_length"] == "10+ years", F.lit(10))
         .when(t["emp_length"].rlike(r"^[1-9] years?$"),
               F.regexp_extract(t["emp_length"], r"^([1-9])", 1).try_cast("int"))
         .otherwise(F.lit(None).cast("int"))
    )
    # fechas "Mon-YYYY"
    conv["issue_d"] = mes_anio_a_fecha(F.col("issue_d"))
    conv["earliest_cr_line"] = mes_anio_a_fecha(F.col("earliest_cr_line"))
    conv["last_pymnt_d"] = mes_anio_a_fecha(F.col("last_pymnt_d"))    # auxiliar de la etiqueta

    # columna original de cada convertida y valores que se aceptan como "ausente legítimo"
    origen = {c: c for c in conv}
    origen.update({"term_months": "term", "emp_length_years": "emp_length"})
    ausente_legitimo = {"emp_length_years": ["n/a"]}

    checks = []
    for c_dest, c_orig in origen.items():
        legit = ausente_legitimo.get(c_dest, [])
        fallo = t[c_orig].isNotNull() & ~t[c_orig].isin(legit) & conv[c_dest].isNull() \
            if legit else t[c_orig].isNotNull() & conv[c_dest].isNull()
        checks += [F.sum(fallo.cast("int")).alias(f"{c_dest}__fallos"),
                   F.count(t[c_orig]).alias(f"{c_dest}__no_nulos")]
    r = df.agg(*checks).collect()[0].asDict()
    filas_cast = [[c_dest, origen[c_dest], r[f"{c_dest}__no_nulos"], r[f"{c_dest}__fallos"] or 0]
                  for c_dest in origen]
    escribir_csv(os.path.join(resultados, "conversiones.csv"), filas_cast,
                 ["columna_destino", "columna_origen", "valores_no_nulos", "casts_fallidos"])
    fallidos = {f[0]: f[3] for f in filas_cast if f[3] > 0}
    assert not fallidos, f"casts que fallarían en silencio: {fallidos}"
    print(f"\nConversión de tipos: {len(filas_cast)} columnas, 0 casts fallidos (assert OK)")

    # aplicar conversiones
    df = df.select(
        "id", t["loan_status"].alias("loan_status"),
        *[conv[c].alias(c) for c in conv],
        *[t[c].alias(c) for c in CATEGORICAS],
    )

    # Etiqueta: impago antes del mes HORIZONTE_MESES (regla validada con DuckDB)
    corte = df.agg(F.max("last_pymnt_d")).first()[0]          # fecha de corte calculada de los datos (2019-03-01)
    m_max = corte.year * 12 + corte.month - 1 - (HORIZONTE_MESES + MARGEN_MESES)
    fecha_max_emision = corte.replace(year=m_max // 12, month=m_max % 12 + 1, day=1)
    d_lp = F.coalesce(F.months_between("last_pymnt_d", "issue_d"), F.lit(0.0))   # nulo = nunca pagó
    d_cuo = F.round((F.col("total_rec_prncp") + F.col("total_rec_int")) / F.col("installment"))
    df = (df.withColumn("meses_impago", F.least(d_lp, d_cuo))
            .withColumn("meses_ult_pago", d_lp)
            .withColumn("elegible", F.col("issue_d") <= F.add_months(F.lit(corte), -(HORIZONTE_MESES + MARGEN_MESES)))
            .withColumn("label", (F.col("loan_status").isin(ESTADOS_IMPAGO)
                                  & (F.col("meses_impago") < HORIZONTE_MESES)).cast("int"))
            .drop(*AUX_ETIQUETA))                               # las auxiliares se eliminan justo después
    assert not set(AUX_ETIQUETA) & set(df.columns), "quedan columnas auxiliares de la etiqueta"
    print(f"Fecha de corte: {corte} | horizonte {HORIZONTE_MESES} meses + margen {MARGEN_MESES} -> "
          f"entran los préstamos emitidos hasta {fecha_max_emision}")
    df_tipos = df.persist(StorageLevel.MEMORY_AND_DISK)    # referencia persistida: se libera en el paso 6
    df = df_tipos
    rec.anotar("tipos convertidos y etiqueta", df.count(),
               f"sin descartes (conversión y etiqueta a {HORIZONTE_MESES} meses)")

    # -------------------------------------------------------------------------
    # PASO 5. Reglas de filas
    # -------------------------------------------------------------------------
    # 5a. Préstamos 2007-2012 sin bloque de buró (tot_cur_bal y ~35 columnas más
    #     nulas a la vez). Incluye los 'Does not meet the credit policy' (2007-2010).
    df = df.filter(F.col("tot_cur_bal").isNotNull())
    rec.anotar("con bloque de buró", df.count(),
               "tot_cur_bal y resto del buró nulos (préstamos 2007-2012)")

    # 5b. Joint App: annual_inc y dti individuales no representan la solicitud
    #     (ingresos 0, dti nulo o 999). LC evalúa con los valores conjuntos.
    es_joint = F.col("application_type") == "Joint App"
    #     (3 Joint App no traen dti_joint: quedan con dti nulo y caen en el filtro 5c)
    n_joint = df.filter(es_joint).count()
    n_joint_sin_ingreso = df.filter(es_joint & F.col("annual_inc_joint").isNull()).count()
    assert n_joint_sin_ingreso == 0, "hay Joint App sin annual_inc_joint"
    print(f"  Joint App: {n_joint:,} filas usan annual_inc_joint y dti_joint")
    df = (df.withColumn("annual_inc", F.when(es_joint, F.col("annual_inc_joint")).otherwise(F.col("annual_inc")))
            .withColumn("dti", F.when(es_joint, F.col("dti_joint")).otherwise(F.col("dti")))
            .drop("annual_inc_joint", "dti_joint"))

    # 5c. dti imposible o ausente
    df = df.filter(F.col("dti").isNotNull() & (F.col("dti") >= 0) & (F.col("dti") <= 100))
    rec.anotar("dti válido (0-100)", df.count(), "dti nulo, negativo o > 100")

    # 5d. ingresos no positivos
    df = df.filter(F.col("annual_inc") > 0)
    rec.anotar("annual_inc > 0", df.count(), "ingresos anuales <= 0")

    # 5e. historial crediticio: fecha válida y anterior a la emisión
    df = df.filter(F.col("earliest_cr_line").isNotNull() & F.col("issue_d").isNotNull()
                   & (F.col("earliest_cr_line") <= F.col("issue_d")))
    rec.anotar("earliest_cr_line válida", df.count(), "fecha nula o posterior a issue_d")

    # 5f. revol_util: nulo con saldo revolving > 0 (no imputable) o > 150 % (implausible)
    df = df.filter(~(F.col("revol_util").isNull() & (F.col("revol_bal") > 0)))
    rec.anotar("revol_util imputable", df.count(), "revol_util nulo con revol_bal > 0")
    df = df.filter(F.col("revol_util").isNull() | (F.col("revol_util") <= 150))
    rec.anotar("revol_util <= 150", df.count(), "uso revolving > 150 % (valores hasta 892)")

    # 5g. nulos residuales muy raros (<0,02 % de filas): se quita la fila
    cond = None
    for c in NULOS_RESIDUALES_ELIMINAR_FILA:
        cond = F.col(c).isNotNull() if cond is None else cond & F.col(c).isNotNull()
    df = df.filter(cond)
    rec.anotar("sin nulos residuales raros", df.count(),
               "nulos en " + ", ".join(NULOS_RESIDUALES_ELIMINAR_FILA))

    # 5h. Tabla de censura por año (población limpia de todos los años, antes del filtro de
    #     fecha): tasa a 24 meses frente a la tasa entre terminados y el % de terminados.
    #     El filtro de fecha va al final porque los filtros conmutan (mismo resultado).
    es_term = F.col("loan_status").isin(ESTADOS_TERMINADOS)
    cen = (df.groupBy(F.year("issue_d").alias("anio"))
             .agg(F.sum(F.col("elegible").cast("int")).alias("n_24m"),
                  (100 * F.avg(F.when(F.col("elegible"), F.col("label")))).alias("tasa_24m_pct"),
                  F.sum(es_term.cast("int")).alias("n_terminados"),
                  (100 * F.avg(F.when(es_term, F.col("loan_status").isin(ESTADOS_IMPAGO_TERMINADOS).cast("int"))))
                  .alias("tasa_terminados_pct"),
                  (100 * F.avg(es_term.cast("int"))).alias("pct_terminado"))
             .orderBy("anio").collect())
    filas_cen = [[r["anio"], r["n_24m"], "" if r["tasa_24m_pct"] is None else round(r["tasa_24m_pct"], 2),
                  r["n_terminados"], "" if r["tasa_terminados_pct"] is None else round(r["tasa_terminados_pct"], 2),
                  round(r["pct_terminado"], 1)] for r in cen]
    escribir_csv(os.path.join(resultados, "censura_por_anio.csv"), filas_cen,
                 ["anio", "n_24m", "tasa_24m_pct", "n_terminados", "tasa_terminados_pct", "pct_terminado"])
    print("\nCensura por año (tasa a 24 meses frente a tasa entre terminados):")
    for f in filas_cen:
        print(f"    {f[0]}: n_24m={f[1]:>8,}  tasa_24m={f[2]!s:>6} %  terminados={f[3]:>8,}  "
              f"tasa_terminados={f[4]!s:>6} %  terminado={f[5]} %")

    # Resumen de la etiqueta (población limpia y elegible; después no se descartan más filas)
    eleg = df.filter(F.col("elegible"))
    es_impago = F.col("loan_status").isin(ESTADOS_IMPAGO)
    st = eleg.agg(F.count("*").alias("n"), F.sum("label").alias("pos_min"),
                  F.sum((es_impago & (F.col("meses_ult_pago") < HORIZONTE_MESES)).cast("int")).alias("pos_ult_pago"),
                  F.sum((es_impago & (F.col("meses_impago") >= HORIZONTE_MESES)).cast("int")).alias("tardios"),
                  F.sum((F.col("loan_status") == "Current").cast("int")).alias("current")).first()
    pct_antes_h = eleg.filter(F.year("issue_d").between(2012, 2013) & es_impago) \
                      .agg(100 * F.avg((F.col("meses_impago") < HORIZONTE_MESES).cast("double"))).first()[0]
    etiqueta_stats = {"positivos_regla_min": int(st["pos_min"] or 0),
                      "positivos_regla_ultimo_pago": int(st["pos_ult_pago"] or 0),
                      "impagos_tardios": int(st["tardios"] or 0),
                      "pct_impagos_antes_h_2012_2013": round(float(pct_antes_h), 2) if pct_antes_h is not None else None,
                      "current_incluidos": int(st["current"] or 0)}

    # 5i. Solo préstamos con el resultado a 24 meses observable
    df = df.filter(F.col("elegible")).drop("elegible")
    rec.anotar(f"emitidos hasta {fecha_max_emision:%Y-%m}", df.count(),
               f"resultado a {HORIZONTE_MESES} meses aún no observable "
               f"(corte {corte:%Y-%m} menos {HORIZONTE_MESES + MARGEN_MESES} meses)")

    # -------------------------------------------------------------------------
    # PASO 6. Imputaciones con significado (constantes; ver informe) y derivadas.
    #   mths_since_recent_bc se imputa con la mediana del train en el Pipeline de
    #   04_modelos.py (Imputer), así que aquí queda nula.
    # -------------------------------------------------------------------------
    df = df.withColumn("issue_year", F.year("issue_d"))
    imputaciones = [
        # (columna, valor, motivo)
        ("emp_length_years", 0, "n/a o nulo: sin antigüedad declarada; se marca en emp_length_desconocida"),
        ("revol_util", 0.0, "nulo con revol_bal = 0: sin uso revolving"),
        ("mths_since_recent_inq", 25.0, "nulo con inq_last_6mths = 0 (99,99 %): sin consultas en 24 meses; 25 = tope observado"),
        ("mo_sin_old_il_acct", 0.0, "nulo con num_il_tl = 0 (99,9 %): sin cuentas a plazos"),
        ("bc_util", 0.0, "nulo con total_bc_limit = 0: sin límite de tarjeta"),
        ("bc_open_to_buy", 0.0, "nulo con total_bc_limit = 0: sin crédito disponible en tarjeta"),
        ("percent_bc_gt_75", 0.0, "nulo: sin tarjetas con saldo"),
        ("num_tl_120dpd_2m", 0.0, "moda (99,9 % de los no nulos son 0)"),
    ]
    conteos = df.agg(*[F.sum(F.col(c).isNull().cast("int")).alias(c)
                       for c in [c for c, _, _ in imputaciones] + IMPUTAR_EN_PIPELINE]).collect()[0].asDict()
    df = df.withColumn("emp_length_desconocida", F.col("emp_length_years").isNull().cast("double"))
    df = df.fillna({c: v for c, v, _ in imputaciones})
    n_actual = df.count()
    filas_imp = [[c, v, conteos[c] or 0, round(100.0 * (conteos[c] or 0) / n_actual, 2), m]
                 for c, v, m in imputaciones]
    filas_imp += [[c, "mediana del train", conteos[c] or 0, round(100.0 * (conteos[c] or 0) / n_actual, 2),
                   "Imputer en el Pipeline de modelos (sección 7), ajustado con el train de cada experimento; "
                   "en el Parquet queda nula"]
                  for c in IMPUTAR_EN_PIPELINE]
    escribir_csv(os.path.join(resultados, "imputaciones.csv"), filas_imp,
                 ["columna", "valor", "filas_imputadas", "pct", "motivo"])
    print("\nImputaciones:")
    for c, v, filas, _, m in filas_imp:
        print(f"  {c:25s} -> {v!s:17s} filas={filas:>8,}  {m}")

    df = (df
          .withColumn("fico_score", (F.col("fico_range_low") + F.col("fico_range_high")) / 2.0)
          .withColumn("credit_hist_months",
                      F.round(F.months_between("issue_d", "earliest_cr_line")).cast("double"))
          .withColumn("term_months", F.col("term_months").cast("double"))
          .withColumn("emp_length_years", F.col("emp_length_years").cast("double"))
          # ANY (2014+), OTHER (2008-2012) y NONE: 0,04 % en total -> una sola categoría
          .withColumn("home_ownership",
                      F.when(F.col("home_ownership").isin("ANY", "OTHER", "NONE"), F.lit("OTHER"))
                       .otherwise(F.col("home_ownership"))))
    rec.anotar("tabla final", df.count(), "imputación y derivadas: sin descartes")

    final = df.select("id", "issue_d", "issue_year", "label", *CATEGORICAS, *NUMERICAS)
    final = final.persist(StorageLevel.MEMORY_AND_DISK)
    n_final = final.count()
    df_tipos.unpersist()   # se libera la referencia persistida en el paso 4 (no un DataFrame derivado)
    fuera = set(AUX_ETIQUETA + ["loan_status", "meses_impago", "meses_ult_pago", "elegible"]) & set(final.columns)
    assert not fuera, f"columnas auxiliares de la etiqueta en la tabla final: {fuera}"

    # -------------------------------------------------------------------------
    # PASO 7. Validaciones finales (assert)
    # -------------------------------------------------------------------------
    print("\nValidaciones:")
    # 7a. ningún nulo en features (salvo las que imputa el Pipeline), etiqueta ni partición
    obligatorias = ["id", "issue_d", "issue_year", "label"] + CATEGORICAS + \
                   [c for c in NUMERICAS if c not in IMPUTAR_EN_PIPELINE]
    nulos = final.agg(*[F.sum(F.col(c).isNull().cast("int")).alias(c) for c in obligatorias]) \
                 .collect()[0].asDict()
    con_nulos = {c: v for c, v in nulos.items() if v}
    assert not con_nulos, f"columnas con nulos: {con_nulos}"
    # NaN también rompe VectorAssembler
    nans = final.agg(*[F.sum(F.isnan(c).cast("int")).alias(c) for c in NUMERICAS]).collect()[0].asDict()
    assert not any(nans.values()), f"NaN en: {[c for c, v in nans.items() if v]}"
    print(f"  OK sin nulos ni NaN en {len(obligatorias)} columnas "
          f"({', '.join(IMPUTAR_EN_PIPELINE)} se imputa en el Pipeline)")
    n_ids = final.select("id").distinct().count()
    assert n_ids == n_final, f"ids duplicados: {n_final - n_ids}"
    print(f"  OK id único ({n_ids:,} préstamos distintos)")

    # 7b. rangos de negocio
    stats = final.agg(*[F.min(c).alias(f"{c}__min") for c in NUMERICAS + ["label"]],
                      *[F.max(c).alias(f"{c}__max") for c in NUMERICAS + ["label"]]).collect()[0].asDict()
    filas_rango = []
    for c in NUMERICAS + ["label"]:
        lo, hi = stats[f"{c}__min"], stats[f"{c}__max"]
        rmin, rmax = RANGOS.get(c, (0, None))     # por defecto: no negativo
        ok = (rmin is None or lo >= rmin) and (rmax is None or hi <= rmax)
        filas_rango.append([c, lo, hi, rmin, rmax, "OK" if ok else "FALLO"])
    escribir_csv(os.path.join(resultados, "rangos_finales.csv"), filas_rango,
                 ["columna", "min", "max", "min_permitido", "max_permitido", "estado"])
    fallos = [f for f in filas_rango if f[5] != "OK"]
    assert not fallos, f"rangos fuera de negocio: {fallos}"
    terms = {r[0] for r in final.select("term_months").distinct().collect()}
    assert terms <= {36.0, 60.0}, f"term distinto de 36/60: {terms}"
    grades = {r[0] for r in final.select("grade").distinct().collect()}
    assert grades <= set("ABCDEFG"), f"grade inesperado: {grades}"
    print(f"  OK rangos de negocio en {len(filas_rango)} columnas; term in {{36,60}}; grade in A-G")

    # 7c. sanidad de la etiqueta: tasa global, tasa por grade (creciente de A a G) y filas
    tasa = final.agg(F.avg("label")).collect()[0][0]
    por_grade = final.groupBy("grade").agg(F.count("*").alias("n"), F.avg("label").alias("tasa")) \
                     .orderBy("grade").collect()
    por_anio = final.groupBy("issue_year").agg(F.count("*").alias("n"), F.avg("label").alias("tasa")) \
                    .orderBy("issue_year").collect()
    escribir_csv(os.path.join(resultados, "tasa_impago_grade.csv"),
                 [[r["grade"], r["n"], round(100 * r["tasa"], 2)] for r in por_grade],
                 ["grade", "n", "tasa_impago_pct"])
    escribir_csv(os.path.join(resultados, "tasa_impago_anio.csv"),
                 [[r["issue_year"], r["n"], round(100 * r["tasa"], 2)] for r in por_anio],
                 ["issue_year", "n", "tasa_impago_pct"])
    # misma tabla que la sección 4 del notebook (el resto del análisis exploratorio está solo en el notebook)
    por_purpose = final.groupBy("purpose").agg(F.count("*").alias("n"), (100 * F.avg("label")).alias("tasa")) \
                       .orderBy(F.desc("tasa")).collect()
    escribir_csv(os.path.join(resultados, "tasa_impago_purpose.csv"),
                 [[r["purpose"], r["n"], round(r["tasa"], 2)] for r in por_purpose],
                 ["purpose", "n", "tasa_impago_pct"])
    print(f"  Tasa de impago a {HORIZONTE_MESES} meses: {100 * tasa:.2f} %")
    for r in por_grade:
        print(f"    grade {r['grade']}: n={r['n']:>9,}  impago={100 * r['tasa']:.2f} %")
    tasas = [r["tasa"] for r in por_grade]
    assert 0.115 <= tasa <= 0.14, f"tasa de impago a {HORIZONTE_MESES} meses fuera de lo esperado (~12,8 %): {tasa:.4f}"
    if completo:
        assert all(a < b for a, b in zip(tasas, tasas[1:])), "la tasa de impago no crece de A a G"
        assert abs(n_final - FILAS_ESPERADAS) <= 0.005 * FILAS_ESPERADAS, \
            f"filas finales {n_final:,} lejos de las esperadas ({FILAS_ESPERADAS:,})"
    else:   # con muestra, los grades pequeños (F, G) tienen ruido: se toleran caídas de hasta 3 puntos
        assert all(b - a > -0.03 for a, b in zip(tasas, tasas[1:])), "la tasa de impago no crece de A a G"
    print(f"  OK etiqueta: {n_final:,} filas, tasa {100 * tasa:.2f} % y creciente de A a G")
    print(f"  Positivos con la regla min(último pago, cuotas): {etiqueta_stats['positivos_regla_min']:,} | "
          f"solo con el último pago: {etiqueta_stats['positivos_regla_ultimo_pago']:,}")
    print(f"  Impagos a partir del mes {HORIZONTE_MESES} (quedan con label 0): {etiqueta_stats['impagos_tardios']:,} | "
          f"préstamos Current incluidos (label 0): {etiqueta_stats['current_incluidos']:,}")
    print(f"  En 2012-2013 (totalmente observados), el {etiqueta_stats['pct_impagos_antes_h_2012_2013']} % "
          f"de los impagos ocurre antes del mes {HORIZONTE_MESES}")

    # -------------------------------------------------------------------------
    # PASO 8. Escritura y metadatos
    # -------------------------------------------------------------------------
    rec.guardar(resultados)
    final.write.mode("overwrite").parquet(parquet)

    columnas_finales = {
        "id": "id", "fecha": "issue_d", "anio": "issue_year", "label": "label",
        "categoricas": CATEGORICAS, "numericas": NUMERICAS,
        "filas": n_final, "tasa_impago": round(tasa, 4),
        "imputacion_mths_since_recent_bc": "Imputer(strategy='median') en el Pipeline de modelos, "
                                           "ajustado con el train de cada experimento",
        "nulos_permitidos": IMPUTAR_EN_PIPELINE,
        "etiqueta": f"impago antes del mes {HORIZONTE_MESES} (ver etiqueta_resumen.json)",
        "particion_sugerida": {"train": f"2012 <= issue_year <= {ANIO_FIN_TRAIN}",
                               "test": f"issue_year = {ANIO_FIN_TRAIN + 1}"},
    }
    with open(os.path.join(resultados, "columnas_finales.json"), "w", encoding="utf-8") as f:
        json.dump(columnas_finales, f, indent=2, ensure_ascii=False)
    etiqueta_resumen = {"corte": corte.isoformat(), "horizonte_meses": HORIZONTE_MESES,
                        "margen_meses": MARGEN_MESES, "fecha_max_emision": fecha_max_emision.isoformat(),
                        "filas": n_final, "tasa_impago": round(float(tasa), 6), **etiqueta_stats}
    with open(os.path.join(resultados, "etiqueta_resumen.json"), "w", encoding="utf-8") as f:
        json.dump(etiqueta_resumen, f, indent=2, ensure_ascii=False)

    final.printSchema()
    print(f"\nParquet escrito en {parquet}: {n_final:,} filas, "
          f"{len(CATEGORICAS)} categóricas + {len(NUMERICAS)} numéricas")
    if not completo:
        print(f"Siguiente paso con esta muestra: python 03_fuga.py --muestra {etiqueta_muestra(args.muestra)} "
              f"y python 04_modelos.py --muestra {etiqueta_muestra(args.muestra)}")
    print(f"Tiempo total: {time.time() - t0:.1f} s")
    final.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
