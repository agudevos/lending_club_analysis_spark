"""
informe.py
Genera el informe en PDF del trabajo final de Big Data (Lending Club con Apache Spark)
a partir de los resultados que escriben el notebook Lending_Club_Spark.ipynb y los
scripts 01-04 en la carpeta resultados/ (y, si existen, los de escalabilidad de 05 y 06).

Uso (desde la carpeta Semana 10, después de ejecutar el notebook):
    python informe.py
Salida: informe_lending_club_spark.pdf (y las figuras en informe_figuras/)
Requiere: reportlab y matplotlib (pip install reportlab matplotlib)

Versión 2: etiqueta de impago a 24 meses, experimento C con validación temporal
(2012-2014 -> 2015) y test en 2016, numeración automática de figuras y tablas.
Todas las cifras que dependen de la ejecución se leen de resultados/.
"""
import csv
import json
import math
import os
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(BASE, "resultados")
FIG = os.path.join(BASE, "informe_figuras")
SALIDA = os.path.join(BASE, "informe_lending_club_spark.pdf")
os.makedirs(FIG, exist_ok=True)

AUTOR = "Agustín Devós Bono"
ASIGNATURA = "Integración, Gestión y Procesamiento de Datos a Gran Escala"
MASTER = "Máster en Ingeniería del Software e Inteligencia Artificial"
FECHA = date.today().strftime("%d/%m/%Y")
URL_REPO = None  # sustituir por la URL del repositorio, p. ej. "https://github.com/usuario/lending-club-spark"

AZUL, NARANJA, VERDE, AMARILLO, VIOLETA, GRIS = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#9c9c9c"
COLOR_MODELO = {"LogisticRegression": AZUL, "DecisionTree": VERDE, "RandomForest": AMARILLO, "GBT": VIOLETA}
NOMBRE_CORTO = {"LogisticRegression": "Regresión logística", "DecisionTree": "Árbol de decisión",
                "RandomForest": "Random Forest", "GBT": "GBT"}
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
         "noviembre", "diciembre"]
NUMEROS = {2: "dos", 3: "tres", 4: "cuatro", 5: "cinco", 6: "seis", 7: "siete", 8: "ocho"}
# Descripción breve de las variables para redactar las importancias
GLOSARIO = {"sub_grade": "subnota de Lending Club", "grade": "nota de Lending Club", "int_rate": "tipo de interés",
            "addr_state": "estado de residencia", "dti": "ratio de deuda sobre ingresos",
            "avg_cur_bal": "saldo medio de las cuentas", "loan_amnt": "importe solicitado",
            "acc_open_past_24mths": "cuentas abiertas en los últimos 24 meses",
            "home_ownership": "situación de vivienda", "emp_length_desconocida": "antigüedad laboral no declarada",
            "emp_length_years": "antigüedad laboral", "mort_acc": "número de hipotecas", "term_months": "plazo",
            "fico_score": "puntuación FICO", "annual_inc": "ingresos anuales", "installment": "cuota mensual",
            "num_actv_rev_tl": "cuentas revolving activas", "revol_bal": "saldo revolving",
            "revol_util": "uso del crédito revolving", "verification_status": "verificación de ingresos",
            "purpose": "finalidad del préstamo", "tot_hi_cred_lim": "límite total de crédito",
            "bc_open_to_buy": "crédito disponible en tarjetas", "total_bc_limit": "límite de tarjetas",
            "num_tl_op_past_12m": "cuentas abiertas en los últimos 12 meses",
            "mo_sin_old_rev_tl_op": "antigüedad de la cuenta revolving más antigua",
            "mo_sin_rcnt_tl": "meses desde la última cuenta abierta",
            "credit_hist_months": "antigüedad del historial de crédito", "inq_last_6mths": "consultas al buró en 6 meses",
            "mths_since_recent_inq": "meses desde la última consulta al buró", "total_acc": "número total de cuentas",
            "tot_cur_bal": "saldo total actual", "bc_util": "uso de las tarjetas",
            "total_bal_ex_mort": "saldo sin hipoteca", "initial_list_status": "tipo de listado inicial",
            "application_type": "tipo de solicitud (individual o conjunta)"}


# ---------------------------------------------------------------------------
# Lectura de resultados y formato de números (coma decimal, punto de miles)
# ---------------------------------------------------------------------------
def leer_csv(nombre, obligatorio=True):
    ruta = os.path.join(RES, nombre)
    if not os.path.exists(ruta):
        if obligatorio:
            raise FileNotFoundError(f"Falta {ruta}: ejecuta antes el notebook")
        return []
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def leer_json(nombre, obligatorio=True):
    ruta = os.path.join(RES, nombre)
    if not os.path.exists(ruta):
        if obligatorio:
            raise FileNotFoundError(f"Falta {ruta}: ejecuta antes el notebook")
        return {}
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def n(x):
    """Entero con punto de miles."""
    return f"{int(round(float(x))):,}".replace(",", ".")


def d(x, dec=2):
    """Decimal con coma."""
    return f"{float(x):.{dec}f}".replace(".", ",")


def pct(x, dec=1):
    return f"{d(x, dec)} %"


def signo(x, dec=3):
    return ("+" if x >= 0 else "") + d(x, dec)


def mes_anio(iso):
    a, m = iso[:4], int(iso[5:7])
    return f"{MESES[m - 1]} de {a}"


def lista_es(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " y " + items[-1]


def valor_es(v):
    if isinstance(v, float) and not v.is_integer():
        return f"{v:g}".replace(".", ",")
    return n(v)


def params_es(p):
    return ", ".join(f"{k} = {valor_es(v)}" for k, v in p.items())


metricas = leer_csv("metricas_modelos.csv")
recuentos = leer_csv("recuentos_limpieza.csv")
auc_var = leer_csv("auc_por_variable.csv")
auc_ctrl = leer_csv("auc_control_fuga.csv", obligatorio=False)
tasa_grade = leer_csv("tasa_impago_grade.csv")
tasa_purpose = leer_csv("tasa_impago_purpose.csv", obligatorio=False)
terminados = leer_csv("terminados_por_anio.csv")
censura = leer_csv("censura_por_anio.csv")
rech_anio = leer_csv("rechazados_por_anio.csv", obligatorio=False)
tiempos_nb = leer_csv("tiempos_notebook.csv")
tiempos_mod = leer_csv("tiempos_modelos.csv", obligatorio=False)
importancias = leer_csv("importancia_variables.csv")
roc = leer_csv("curvas_roc.csv")
decisiones = leer_csv("decision_columnas.csv")
conversiones = leer_csv("conversiones.csv", obligatorio=False)
tuning_val = leer_csv("tuning_validacion.csv")
mejores_b = leer_json("mejores_hiperparametros.json")
mejores_c = leer_json("mejores_hiperparametros_C.json")
cols_finales = leer_json("columnas_finales.json")
perfil = leer_json("perfil_resumen.json", obligatorio=False)
etq = leer_json("etiqueta_resumen.json")
part = leer_json("particiones.json")
cambios_prod = leer_csv("cambios_producto.csv", obligatorio=False)   # celda 61 / 04_modelos.py
FRAC_TUNING = 0.25   # fracción del entrenamiento con la que se ajustan Random Forest y GBT (configuración)


def fila(exp, modelo, pesos=None):
    for f in metricas:
        if f["experimento"] == exp and f["modelo"] == modelo and (pesos is None or f["pesos"] == pesos):
            return f
    return None


MODELOS = ["LogisticRegression", "DecisionTree", "RandomForest", "GBT"]
REF = "Nota Lending Club (sub_grade)"
ref_b_f, ref_c_f = fila("aleatoria", REF), fila("temporal", REF)
ref_a, ref_c = float(ref_b_f["auc_roc"]), float(ref_c_f["auc_roc"])
ref_a_pr, ref_c_pr = float(ref_b_f["auc_pr"]), float(ref_c_f["auc_pr"])
B = {m: fila("B_ajustado", m) for m in MODELOS}
Cm = {m: fila("C_temporal", m) for m in MODELOS}
A_sin = {m: fila("A_defecto", m, "no") for m in MODELOS}
A_con = {m: fila("A_defecto", m, "si") for m in MODELOS}
auc = lambda f: float(f["auc_roc"])
mejor_b = max(MODELOS, key=lambda m: auc(B[m]))
mejor_c = max(MODELOS, key=lambda m: auc(Cm[m]))
caidas = {m: auc(B[m]) - auc(Cm[m]) for m in MODELOS}
mas_estable = min(MODELOS, key=lambda m: abs(caidas[m]))
mas_fragil = max(MODELOS, key=lambda m: caidas[m])


def txt_cambio_auc():
    """Describe con signo cómo cambia el AUC de B a C (puede subir o bajar)."""
    cambios = [-caidas[m] for m in MODELOS]
    lo, hi = min(cambios), max(cambios)
    if lo > 0:
        return f"sube entre {d(lo, 3)} y {d(hi, 3)}"
    if hi < 0:
        return f"baja entre {d(-hi, 3)} y {d(-lo, 3)}"
    return f"varía entre {signo(lo)} y {signo(hi)}"

# Población y etiqueta
filas_leidas = int(recuentos[0]["filas"])
filas_finales = int(recuentos[-1]["filas"])
filas_basura = int(perfil.get("filas_basura", filas_leidas - int(recuentos[1]["filas"])))
filas_datos = int(perfil.get("filas_datos", filas_leidas - filas_basura))
n_features = len(cols_finales["categoricas"]) + len(cols_finales["numericas"])
tasa_final = 100 * float(etq["tasa_impago"])
H_MESES, MARGEN = int(etq["horizonte_meses"]), int(etq["margen_meses"])
paso_mayor = max(recuentos[1:], key=lambda r: int(r["descartadas"]))
cont_dec = {}
for r in decisiones:
    clave = r.get("decision") or r.get("valor")
    cont_dec[clave] = cont_dec.get(clave, 0) + 1
n_fuga, n_elim = cont_dec.get("fuga", 0), cont_dec.get("eliminar", 0)
n_conv = len(conversiones)
fallos_conv = sum(int(r["casts_fallidos"]) for r in conversiones) if conversiones else 0
tot_emitidos = sum(int(r["total"]) for r in terminados)
tot_terminados = sum(int(r["terminados"]) for r in terminados)
cens = [r for r in censura if r.get("n_24m") not in (None, "", "0") and r.get("tasa_24m_pct") not in (None, "")]
cens_todos = censura
tasa_term_media = (sum(float(r["tasa_terminados_pct"]) * int(r["n_terminados"]) for r in cens)
                   / max(1, sum(int(r["n_terminados"]) for r in cens)))

# Particiones
pB, pC = part["B"], part["C"]
tasa_test_b = 100 * float(pB["tasa_test"])
P_test = round(int(pB["test"]) * float(pB["tasa_test"]))
N_test = int(pB["test"]) - P_test


def se_auc(a, p, q):
    """Error estándar del AUC (Hanley y McNeil, 1982)."""
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return math.sqrt((a * (1 - a) + (p - 1) * (q1 - a * a) + (q - 1) * (q2 - a * a)) / (p * q))


se_b = se_auc(auc(B[mejor_b]), P_test, N_test)

# Rejillas (se leen de tuning_validacion.csv)
tuning = {"B": [r for r in tuning_val if r.get("experimento", "B") == "B"],
          "C": [r for r in tuning_val if r.get("experimento") == "C"]}


def rejilla(exp, modelo):
    vals = {}
    for r in tuning[exp]:
        if r["modelo"] == modelo:
            for k, v in json.loads(r["parametros"]).items():
                vals.setdefault(k, set()).add(v)
    return {k: sorted(v) for k, v in vals.items()}


def rejilla_txt(exp, modelo):
    partes = []
    for k, vs in rejilla(exp, modelo).items():
        sep = " / " if any(isinstance(v, float) and not v.is_integer() for v in vs) else ", "
        partes.append(f"{k} ∈ {{{sep.join(valor_es(v) for v in vs)}}}")
    return " × ".join(partes)


def n_comb(exp, modelo):
    return sum(1 for r in tuning[exp] if r["modelo"] == modelo)


def mejor_val(exp, modelo):
    filas_m = [r for r in tuning[exp] if r["modelo"] == modelo]
    return max(filas_m, key=lambda r: float(r["auc_validacion"])) if filas_m else None


def bordes(exp, mejores):
    out = []
    for m, params in mejores.items():
        rj = rejilla(exp, m)
        for k, v in params.items():
            vals = rj.get(k, [])
            if len(vals) > 1 and v in (vals[0], vals[-1]):
                out.append(f"{NOMBRE_CORTO.get(m, m)} ({k} = {valor_es(v)}, {'mínimo' if v == vals[0] else 'máximo'})")
    return out


bordes_b, bordes_c = bordes("B", mejores_b), bordes("C", mejores_c)


def empates(exp, modelo, tol=0.0005):
    """Las dos mejores combinaciones de validación si su diferencia es menor que tol."""
    fs = sorted([r for r in tuning[exp] if r["modelo"] == modelo], key=lambda r: -float(r["auc_validacion"]))
    if len(fs) >= 2 and float(fs[0]["auc_validacion"]) - float(fs[1]["auc_validacion"]) < tol:
        return float(fs[0]["auc_validacion"]), float(fs[1]["auc_validacion"])
    return None


def extremos_opuestos(modelo):
    """True si B y C eligen, para todos los hiperparámetros, extremos opuestos de la rejilla."""
    pb, pc = mejores_b.get(modelo, {}), mejores_c.get(modelo, {})
    if not pb or not pc:
        return False
    for k in pb:
        vals = rejilla("B", modelo).get(k, [])
        if len(vals) < 2 or {pb.get(k), pc.get(k)} != {vals[0], vals[-1]}:
            return False
    return True


def gbt_por_profundidad(exp):
    """Mejor AUC de validación del GBT para cada profundidad, ordenado por profundidad."""
    mejor = {}
    for r in tuning[exp]:
        if r["modelo"] == "GBT":
            prof = json.loads(r["parametros"]).get("maxDepth")
            mejor[prof] = max(mejor.get(prof, 0.0), float(r["auc_validacion"]))
    return sorted(mejor.items())


def txt_tuning_actual():
    partes = []
    emp = []
    for exp in ("B", "C"):
        for m in ("LogisticRegression", "DecisionTree"):
            e = empates(exp, m)
            if e:
                emp.append(f"{NOMBRE_CORTO[m]} en {exp} ({d(e[0], 4)} frente a {d(e[1], 4)})")
    if emp:
        partes.append("las dos mejores combinaciones quedan prácticamente empatadas en validación en " + lista_es(emp))
    opu = [NOMBRE_CORTO[m] for m in ("LogisticRegression", "DecisionTree") if extremos_opuestos(m)]
    if opu:
        partes.append(f"B y C eligen extremos opuestos de la rejilla en {lista_es(opu)}")
    txt = ""
    if partes:
        txt = ("En esta ejecución, con la etiqueta a " + str(H_MESES) + " meses, " + ", y además ".join(partes)
               + ": la superficie de validación es plana y la elección entre esos valores apenas importa. ")
    gb = {exp: gbt_por_profundidad(exp) for exp in ("B", "C")}
    min_elegido = all(gb[e] and mejores.get("GBT", {}).get("maxDepth") == gb[e][0][0]
                      for e, mejores in (("B", mejores_b), ("C", mejores_c)))
    decrece = all(all(a[1] > b[1] for a, b in zip(gb[e], gb[e][1:])) for e in gb if gb[e])
    if min_elegido and gb["B"]:
        txt += (f"El GBT vuelve a elegir la profundidad mínima ({gb['B'][0][0]}) en B y en C"
                + (", y su AUC de validación baja siempre al aumentar la profundidad (mejor combinación de cada "
                   "profundidad: en B " + " &gt; ".join(d(a, 4) for _, a in gb["B"]) + " y en C "
                   + " &gt; ".join(d(a, 4) for _, a in gb["C"]) + "), así que el óptimo podría estar en árboles de "
                   "profundidad 1, señal de una relación casi aditiva." if decrece else "."))
    return txt
seg_fase = {r["fase"]: float(r["segundos"]) for r in tiempos_nb}
seg_total = seg_fase.get("total notebook", sum(seg_fase.values()))
seg_mod = {r["fase"]: float(r["segundos"]) for r in tiempos_mod}
seg_tuning_arb = sum(v for k, v in seg_mod.items() if k in ("tuning_RandomForest", "tuning_GBT"))
top_fuga = auc_var[0]
seg_fuga = [r["variable"] for r in auc_var[1:3]]

# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------
plt.rcParams.update({"figure.dpi": 100, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold", "axes.titlesize": 10,
                     "legend.frameon": False, "axes.formatter.use_locale": False})


def fmt_pct(ax, eje="y"):
    f = mticker.FuncFormatter(lambda v, _: (f"{v:.1f}".rstrip("0").rstrip(".")).replace(".", ",") + " %")
    (ax.yaxis if eje == "y" else ax.xaxis).set_major_formatter(f)


def fmt_miles(ax, eje="y"):
    f = mticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", "."))
    (ax.yaxis if eje == "y" else ax.xaxis).set_major_formatter(f)


def fmt_dec(ax, dec=2, eje="y"):
    f = mticker.FuncFormatter(lambda v, _: f"{v:.{dec}f}".replace(".", ","))
    (ax.yaxis if eje == "y" else ax.xaxis).set_major_formatter(f)


def guardar(fig, nombre):
    ruta = os.path.join(FIG, nombre)
    fig.tight_layout()
    fig.savefig(ruta, dpi=200)
    plt.close(fig)
    return ruta


def fig_flujo():
    fig, ax = plt.subplots(figsize=(10, 4.1))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.1); ax.axis("off")
    W, Hc = 1.85, 0.78
    datos, proceso, salida = "#eef1f5", "#dfe8f5", "#fdebd9"

    def caja(x, y, texto, color, w=W):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - Hc / 2), w, Hc, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=color, ec="#5b6b82", lw=1))
        ax.text(x, y, texto, ha="center", va="center", fontsize=9, color="#1f2d3d", linespacing=1.25)

    def flecha(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#5b6b82", lw=1.1, shrinkA=0, shrinkB=0))

    y1, y2, y3 = 3.6, 2.05, 0.5
    xs1 = [1.1, 3.6, 6.1, 8.6]
    caja(xs1[0], y1, "CSV aceptados\n1,7 GB · 151 columnas", datos)
    caja(xs1[1], y1, "Perfil de calidad\n(01_perfil.py)", proceso)
    caja(xs1[2], y1, f"Limpieza y etiqueta\na {H_MESES} meses (02_limpieza.py)", proceso, w=2.0)
    caja(xs1[3], y1, "Parquet\n(tabla limpia)", datos)
    ws1 = [W, W, 2.0, W]
    for i in range(3):
        flecha(xs1[i] + ws1[i] / 2, y1, xs1[i + 1] - ws1[i + 1] / 2, y1)
    xs2 = [1.1, 3.1, 5.1, 7.1, 9.0]
    caja(xs2[0], y2, "CSV rechazados\n1,8 GB", datos, w=1.6)
    caja(xs2[1], y2, "Aprobados frente\na rechazados", proceso, w=1.6)
    caja(xs2[2], y2, "Análisis\nexploratorio", proceso, w=1.6)
    caja(xs2[3], y2, "Prueba de fuga\n(03_fuga.py)", proceso, w=1.6)
    caja(xs2[4], y2, "SparkML: A, B y C\n(04_modelos.py)", proceso, w=1.6)
    flecha(xs2[0] + 0.8, y2, xs2[1] - 0.8, y2)
    # bus desde el Parquet hacia los análisis
    ybus = (y1 + y2) / 2
    ax.plot([xs1[3], xs1[3]], [y1 - Hc / 2, ybus], color="#5b6b82", lw=1.1)
    ax.plot([xs2[1], xs2[4]], [ybus, ybus], color="#5b6b82", lw=1.1)
    for x in xs2[1:]:
        flecha(x, ybus, x, y2 + Hc / 2)
    # bus hacia resultados
    ybus2 = (y2 + y3) / 2
    for x in xs2[1:]:
        ax.plot([x, x], [y2 - Hc / 2, ybus2], color="#5b6b82", lw=1.1)
    ax.plot([xs2[1], xs2[4]], [ybus2, ybus2], color="#5b6b82", lw=1.1)
    caja(5.1, y3, "resultados/\n(CSV y JSON)", salida, w=1.8)
    caja(8.0, y3, "informe.py\n(tablas, figuras y PDF)", salida, w=2.1)
    flecha(5.1, ybus2, 5.1, y3 + Hc / 2)
    flecha(6.0, y3, 6.95, y3)
    return guardar(fig, "flujo.png")


def fig_recuentos():
    fig, ax = plt.subplots(figsize=(8, 3.0))
    pasos = [r for r in recuentos if int(r["descartadas"]) > 0]
    etiquetas = [r["paso"] for r in pasos][::-1]
    valores = [int(r["descartadas"]) for r in pasos][::-1]
    ax.barh(etiquetas, valores, color=NARANJA, height=0.6)
    ax.set_xscale("log")
    for i, v in enumerate(valores):
        ax.text(v * 1.15, i, n(v), va="center", fontsize=8)
    ax.set_xlabel("filas descartadas (escala logarítmica)")
    ax.set_title("Filas descartadas en cada paso de la limpieza")
    ax.set_xlim(1, max(valores) * 8)
    ax.grid(axis="y", visible=False)
    return guardar(fig, "recuentos.png")


def fig_censura():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    xs = [r["anio"] for r in cens]
    t24 = [float(r["tasa_24m_pct"]) for r in cens]
    tt = [float(r["tasa_terminados_pct"]) for r in cens]
    x = range(len(xs))
    axs[0].bar([i - 0.2 for i in x], tt, width=0.38, color=GRIS, label="tasa entre préstamos terminados")
    axs[0].bar([i + 0.2 for i in x], t24, width=0.38, color=AZUL, label=f"impago a {H_MESES} meses")
    for i in x:
        axs[0].text(i - 0.2, tt[i] + 0.4, d(tt[i], 1), ha="center", fontsize=7.5)
        axs[0].text(i + 0.2, t24[i] + 0.4, d(t24[i], 1), ha="center", fontsize=7.5)
    axs[0].set_xticks(list(x)); axs[0].set_xticklabels(xs)
    axs[0].set_ylim(0, max(tt) * 1.3); fmt_pct(axs[0]); axs[0].legend(loc="upper left", fontsize=8)
    axs[0].set_title("Tasa de impago por año de emisión")
    t = terminados
    ys = [r["anio"] for r in t if int(r["anio"]) >= 2012]
    tot = [int(r["total"]) for r in t if int(r["anio"]) >= 2012]
    ter = [int(r["terminados"]) for r in t if int(r["anio"]) >= 2012]
    axs[1].bar(ys, tot, color="#c9dcf5", width=0.7, label="emitidos")
    axs[1].bar(ys, ter, color=AZUL, width=0.7, label="terminados al corte")
    for i, (a, b) in enumerate(zip(tot, ter)):
        axs[1].text(i, a * 1.02, pct(100 * b / a, 0), ha="center", fontsize=7.5)
    axs[1].set_title("Préstamos emitidos y terminados por año"); fmt_miles(axs[1])
    axs[1].set_ylim(0, max(tot) * 1.15); axs[1].legend(loc="upper left", fontsize=8)
    return guardar(fig, "censura.png")


def fig_eda():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
    g = tasa_grade
    vals = [float(r["tasa_impago_pct"]) for r in g]
    axs[0].bar([r["grade"] for r in g], vals, color=AZUL, width=0.65)
    for i, v in enumerate(vals):
        axs[0].text(i, v + max(vals) * 0.02, d(v, 1), ha="center", fontsize=8)
    axs[0].axhline(tasa_final, color=GRIS, ls="--", lw=1)
    axs[0].set_title("Tasa de impago por grade"); axs[0].set_xlabel("grade (A = menos riesgo)")
    fmt_pct(axs[0]); axs[0].set_ylim(0, max(vals) * 1.2)
    pur = sorted([r for r in tasa_purpose if int(r["n"]) >= 1000], key=lambda r: float(r["tasa_impago_pct"]))
    axs[1].barh([r["purpose"] for r in pur], [float(r["tasa_impago_pct"]) for r in pur], color=AZUL, height=0.65)
    axs[1].axvline(tasa_final, color=GRIS, ls="--", lw=1)
    axs[1].set_title("Tasa de impago por finalidad (más de 1.000 préstamos)")
    axs[1].tick_params(axis="y", labelsize=7.5); axs[1].grid(axis="y", visible=False); fmt_pct(axs[1], "x")
    return guardar(fig, "eda.png")


def fig_rechazados():
    if not rech_anio:
        return None
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    xs = [r["anio"] for r in rech_anio]
    axs[0].bar(xs, [int(r["rechazadas"]) for r in rech_anio], color=NARANJA, width=0.7, label="rechazadas")
    axs[0].bar(xs, [int(r["aprobadas"]) for r in rech_anio], bottom=[int(r["rechazadas"]) for r in rech_anio],
               color=AZUL, width=0.7, label="aprobadas")
    axs[0].set_title("Solicitudes por año"); fmt_miles(axs[0]); axs[0].legend(loc="upper left")
    tasas = [float(r["tasa_aprobacion_pct"]) for r in rech_anio]
    axs[1].plot(xs, tasas, color=AZUL, marker="o", lw=2)
    axs[1].set_title("Tasa de aprobación por año"); fmt_pct(axs[1]); axs[1].set_ylim(0, max(tasas) * 1.3)
    for ax in axs:
        ax.tick_params(axis="x", rotation=45)
    return guardar(fig, "rechazados.png")


def fig_fuga():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    top = auc_var[:15][::-1]
    axs[0].barh([r["variable"] for r in top], [float(r["auc_simetrico"]) for r in top], color=AZUL, height=0.65)
    axs[0].axvline(0.75, color=NARANJA, ls="--", lw=1.2, label="umbral 0,75")
    axs[0].set_xlim(0.5, 1.0); axs[0].set_title("AUC de cada variable por sí sola (15 primeras)")
    axs[0].tick_params(axis="y", labelsize=7.5); axs[0].legend(loc="lower right"); axs[0].grid(axis="y", visible=False)
    if auc_ctrl:
        c = auc_ctrl[::-1]
        axs[1].barh([r["variable_eliminada"] for r in c], [float(r["auc_simetrico"]) for r in c],
                    color=[NARANJA if r["estado"] != "ok" else GRIS for r in c], height=0.65)
        axs[1].axvline(0.75, color=NARANJA, ls="--", lw=1.2)
        axs[1].set_xlim(0.5, 1.0); axs[1].set_title("Control: columnas eliminadas por fuga")
        axs[1].tick_params(axis="y", labelsize=7.5); axs[1].grid(axis="y", visible=False)
    for ax in axs:
        fmt_dec(ax, 2, "x")
    return guardar(fig, "fuga.png")


def fig_pesos():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.1))
    x = range(len(MODELOS))
    for ax, clave, titulo in [(axs[0], "recall_1", "Recall de la clase impago (umbral 0,5)"),
                              (axs[1], "auc_roc", "AUC ROC (eje desde 0,5)")]:
        sin = [float(A_sin[m][clave]) for m in MODELOS]
        con = [float(A_con[m][clave]) for m in MODELOS]
        ax.bar([i - 0.2 for i in x], sin, width=0.38, color=GRIS, label="sin pesos")
        ax.bar([i + 0.2 for i in x], con, width=0.38, color=AZUL, label="con pesos")
        off = 0.01 if clave == "recall_1" else 0.003
        for i in x:
            ax.text(i - 0.2, sin[i] + off, d(sin[i], 2 if clave == "recall_1" else 3), ha="center", fontsize=7)
            ax.text(i + 0.2, con[i] + off, d(con[i], 2 if clave == "recall_1" else 3), ha="center", fontsize=7)
        ax.set_xticks(list(x)); ax.set_xticklabels([NOMBRE_CORTO[m] for m in MODELOS], fontsize=8)
        ax.set_title(titulo); ax.legend(loc="upper left", fontsize=8)
    fmt_dec(axs[0], 1); fmt_dec(axs[1], 2)
    axs[0].set_ylim(0, 1)
    tope = max(float(A_con[m]["auc_roc"]) for m in MODELOS)
    axs[1].set_ylim(0.5, tope + 0.06)
    return guardar(fig, "pesos.png")


def fig_roc():
    fig, ax = plt.subplots(figsize=(5.4, 4.3))
    for m in MODELOS:
        pts = [(float(r["fpr"]), float(r["tpr"])) for r in roc if r["modelo"] == f"{m} (ajustado)"]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLOR_MODELO[m], lw=1.8,
                    label=f"{NOMBRE_CORTO[m]} (AUC {d(B[m]['auc_roc'], 3)})")
    ax.plot([0, 1], [0, 1], color=GRIS, ls=":", lw=1, label="azar (AUC 0,5)")
    ax.set_xlabel("tasa de falsos positivos"); ax.set_ylabel("tasa de verdaderos positivos (recall)")
    ax.set_title("Curvas ROC de los modelos ajustados (experimento B)")
    ax.legend(loc="lower right", fontsize=8); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    fmt_dec(ax, 1); fmt_dec(ax, 1, "x")
    return guardar(fig, "roc.png")


def fig_comparativa():
    fig, ax = plt.subplots(figsize=(9, 3.2))
    grupos = ["Referencia (sub_grade)"] + [NOMBRE_CORTO[m] for m in MODELOS]
    va = [ref_a] + [auc(B[m]) for m in MODELOS]
    vc = [ref_c] + [auc(Cm[m]) for m in MODELOS]
    x = range(len(grupos))
    ax.bar([i - 0.2 for i in x], va, width=0.38, color=AZUL, label="B: partición aleatoria")
    ax.bar([i + 0.2 for i in x], vc, width=0.38, color=NARANJA, label="C: entrenamiento 2012-2015, test 2016")
    for i in x:
        ax.text(i - 0.2, va[i] + 0.003, d(va[i], 3), ha="center", fontsize=7.5)
        ax.text(i + 0.2, vc[i] + 0.003, d(vc[i], 3), ha="center", fontsize=7.5)
    ax.set_xticks(list(x)); ax.set_xticklabels(grupos, fontsize=8)
    ax.set_ylim(0.5, max(va + vc) + 0.05)
    ax.set_ylabel("AUC ROC (eje desde 0,5 = azar)"); ax.set_title("AUC en test: experimento B frente a C")
    fmt_dec(ax, 2); ax.legend(loc="upper left", fontsize=8, ncol=2)
    return guardar(fig, "comparativa.png")


def fig_importancia():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.7))
    imp = [r for r in importancias if r["modelo"] == "GBT"][:12][::-1]
    axs[0].barh([r["variable"] for r in imp], [float(r["importancia_o_coeficiente"]) for r in imp], color=VIOLETA,
                height=0.65)
    lr = sorted([r for r in importancias if r["modelo"] == "LogisticRegression"],
                key=lambda r: -abs(float(r["importancia_o_coeficiente"])))[:12][::-1]
    vals = [float(r["importancia_o_coeficiente"]) for r in lr]
    axs[1].barh([r["variable"] for r in lr], vals, color=[NARANJA if v > 0 else AZUL for v in vals], height=0.65)
    for ax in axs:
        ax.tick_params(axis="y", labelsize=7.5); ax.grid(axis="y", visible=False); fmt_dec(ax, 2, "x")
    axs[0].set_title("GBT: importancia por impureza (12 primeras)")
    axs[1].axvline(0, color=GRIS, lw=1)
    axs[1].set_title("Regresión logística: 12 coeficientes mayores")
    axs[1].set_xlabel("coeficiente estandarizado (naranja = más riesgo)")
    return guardar(fig, "importancia.png")


# ---------------------------------------------------------------------------
# 5.10 Escalabilidad (opcional): solo si existe resultados/escalabilidad_resumen.json,
# que escriben 05_escalabilidad.py y 06_graficas_escalabilidad.py
# ---------------------------------------------------------------------------
esc = leer_json("escalabilidad_resumen.json", obligatorio=False)
NOMBRE_SERIE = {("E1", "csv"): "Limpieza CSV a Parquet (E1)", ("E2", "csv"): "Consulta sobre CSV (E2)",
                ("E2", "csv_gz"): "Consulta sobre CSV .gz (E2)", ("E2", "parquet_crudo"): "Consulta sobre Parquet crudo (E2)",
                ("E2", "parquet_limpio"): "Consulta sobre Parquet limpio (E2)",
                ("E2", "csv_rechazados"): "Consulta sobre rechazados, CSV (E2)",
                ("E3", "LR"): "Entrenamiento regresión logística (E3)", ("E3", "GBT"): "Entrenamiento GBT (E3)"}
NOMBRE_TEXTO = {("E1", "csv"): "la limpieza del CSV a Parquet", ("E2", "csv"): "la consulta sobre CSV",
                ("E2", "csv_gz"): "la consulta sobre CSV .gz", ("E2", "parquet_crudo"): "la consulta sobre Parquet crudo",
                ("E2", "parquet_limpio"): "la consulta sobre Parquet limpio",
                ("E2", "csv_rechazados"): "la consulta sobre rechazados", ("E3", "LR"): "el entrenamiento de la regresión "
                "logística", ("E3", "GBT"): "el entrenamiento de GBT"}
NOMBRE_FMT = {"csv": "CSV", "csv_gz": "CSV .gz", "parquet_crudo": "Parquet crudo", "parquet_limpio": "Parquet limpio",
              "csv_rechazados": "rechazados (CSV)"}


def fig_escalabilidad():
    """Speedup de cada serie frente al ideal (izquierda) y tiempos de la consulta por formato (derecha)."""
    if not esc or not esc.get("series"):
        return None
    color = {("E1", "csv"): VIOLETA, ("E2", "csv"): AZUL, ("E2", "csv_gz"): "#d63031", ("E2", "parquet_crudo"): VERDE,
             ("E2", "parquet_limpio"): AMARILLO, ("E2", "csv_rechazados"): NARANJA, ("E3", "LR"): "#0b4f9c",
             ("E3", "GBT"): "#b0461b"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.4))
    cores = sorted({c for s in esc["series"] for c in s["cores"]})
    a1.plot(cores, cores, "--", color=GRIS, lw=1, label="Ideal (S = p)")
    for s in esc["series"]:
        k = (s["experimento"], s["formato"])
        a1.plot(s["cores"], s["speedup"], "o-" if s["experimento"] != "E3" else "s-", color=color.get(k, GRIS),
                lw=1.6, ms=3.5, label=NOMBRE_SERIE.get(k, s["descripcion"]))
    a1.set_xscale("log", base=2)
    a1.set_xticks(cores)
    a1.set_xticklabels([str(c) for c in cores])
    # eje y hasta el mayor speedup con margen (la diagonal ideal se recorta) para que las curvas se distingan
    s_max = max(max(s["speedup"]) for s in esc["series"])
    a1.set_ylim(0, min(max(cores) * 1.05, math.ceil(s_max * 1.2)))
    a1.set_xlabel("Hilos de Spark (local[p])")
    a1.set_ylabel("Speedup S(p)")
    fmt_dec(a1, 0)
    a1.grid(alpha=0.3)
    a1.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fm = esc.get("formatos")
    if fm:
        orden = [f for f in ["csv_gz", "csv", "csv_rechazados", "parquet_crudo", "parquet_limpio"] if f in fm["tiempos"]]
        t1 = fm.get("tiempos_1core") or {}
        x = range(len(orden))
        if t1:
            a2.bar([i - 0.2 for i in x], [t1[f] for f in orden], 0.38, color=GRIS, label="1 hilo")
        a2.bar([i + (0.2 if t1 else 0) for i in x], [fm["tiempos"][f] for f in orden], 0.38 if t1 else 0.6,
               color=AZUL, label=f"{fm['cores']} hilos")
        a2.set_xticks(list(x))
        a2.set_xticklabels([NOMBRE_FMT[f] for f in orden], fontsize=8, rotation=15)
        a2.set_ylabel("Tiempo medio de la consulta (s)")
        fmt_dec(a2, 0)
        a2.grid(axis="y", alpha=0.3)
        a2.legend(fontsize=8, frameon=False)
    else:
        a2.axis("off")
    return guardar(fig, "escalabilidad.png")


# Dato externo fijo: medición de la semana 8 en el mismo portátil (groupBy sobre 2,4 GB)
SEMANA8 = {"gb": 2.4, "s16": 2.1, "f": 0.44}
SERIES_CSV = {("E1", "csv"), ("E2", "csv"), ("E2", "csv_rechazados")}   # leen y convierten texto de un CSV divisible


def fases_e3():
    """Media de cada fase de E3 por modelo y número de hilos, leída de las mediciones crudas (sin calentamientos)."""
    crudo = leer_json("escalabilidad.json", obligatorio=False)
    acc = {}
    for m in crudo.get("mediciones", []):
        if m.get("experimento") != "E3" or m.get("calentamiento") or "error" in m or not m.get("fases"):
            continue
        acc.setdefault(m["formato"], {}).setdefault(int(m["cores"]), []).append(m["fases"])
    res = {}
    for modelo, por_cores in acc.items():
        res[modelo] = {c: {k: sum(f.get(k, 0) for f in lst) / len(lst) for k in lst[0]} for c, lst in por_cores.items()}
    return res


def resumen_escalabilidad_conclusiones():
    """Frase de las conclusiones con las cifras de 5.10 (vacía si no hay experimento de escalabilidad)."""
    if not esc or not esc.get("series"):
        return ""
    series = {(s["experimento"], s["formato"]): s for s in esc["series"]}
    pmax = max(max(s["cores"]) for s in series.values())
    e1, rech, gz = series.get(("E1", "csv")), series.get(("E2", "csv_rechazados")), series.get(("E2", "csv_gz"))
    partes = []
    if e1:
        partes.append(f"la limpieza es {d(e1['speedup'][-1], 1)} veces más rápida que con uno")
    if rech:
        partes.append(f"la consulta sobre los rechazados {d(rech['speedup'][-1], 1)}")
    if not partes:
        return ""
    ef_max = max(s["eficiencia"][-1] for s in series.values())
    fis = esc.get("equipo", {}).get("nucleos_fisicos")
    txt = (f" Con {pmax} hilos {' y '.join(partes)}, aunque la eficiencia no pasa de {d(ef_max, 2)}: "
           + (f"en {fis} núcleos físicos " if fis else "") + "el límite lo marcan los costes fijos")
    if gz and gz["speedup"][-1] < 1.2:
        txt += ", y un CSV en .gz no se paraleliza"
    return txt + "."


def seccion_escalabilidad():
    if not esc or not esc.get("series"):
        return []
    series = {(s["experimento"], s["formato"]): s for s in esc["series"]}
    cfg, eq = esc.get("configuracion", {}), esc.get("equipo", {})
    pmax = max(max(s["cores"]) for s in series.values())
    reps = cfg.get("reps", 1)
    filas_t = []
    for k, s in series.items():
        sp = dict(zip(s["cores"], s["speedup"]))
        ef = dict(zip(s["cores"], s["eficiencia"]))
        filas_t.append([NOMBRE_SERIE.get(k, s["descripcion"]), d(s["t_medio"][0], 1), d(s["t_medio"][-1], 1),
                        d(sp[s["cores"][-1]], 2), d(ef[s["cores"][-1]], 2),
                        d(s["f_amdahl"], 2) if s["f_amdahl"] is not None else "-",
                        d(s["s_max_amdahl"], 1) if s.get("s_max_amdahl") else "-"])
    p0 = min(s["cores"][0] for s in series.values())
    procesador = eq.get("procesador", "portátil").replace(" with Radeon Graphics", "")
    fis, log = eq.get("nucleos_fisicos"), eq.get("nucleos_logicos", pmax)
    nucleos = f"{fis} núcleos físicos y {log} hilos" if fis else f"{log} hilos"
    H = [*subseccion("5.10 Escalabilidad"),
         P("Para comprobar que el procesamiento aprovecha el paralelismo, como en la semana 8, se han medido las fases "
           f"reales del trabajo con 05_escalabilidad.py en el mismo portátil ({procesador}, {nucleos}), variando los "
           "hilos de Spark (local[p]) entre "
           f"{lista_es([str(c) for c in sorted({c for s in series.values() for c in s['cores']})])}. Cada medición "
           "se ejecuta en un proceso Spark nuevo, con una ejecución de calentamiento descartada por experimento y "
           f"formato y {NUMEROS.get(reps, reps) if reps > 1 else 'una'} repetici{'ones' if reps > 1 else 'ón'} por "
           f"configuración, y el mismo reparto en {cfg.get('particiones', 16)} tareas para todo p, de modo que solo "
           "cambia cuántas se ejecutan a la vez. Se mide desde que la sesión está creada (sin el arranque de la JVM). "
           "Hay cuatro experimentos. E1 es la limpieza completa del CSV hasta escribir Parquet. E2 es una misma consulta "
           "analítica (ventana y agregación por año y nota) sobre distintos formatos. E3 es el entrenamiento del Pipeline "
           "con regresión logística y con GBT. E4 es la consulta con volúmenes crecientes. S(p) = T(1)/T(p), "
           "E(p) = S(p)/p y f es la fracción serie de Amdahl, S(p) = 1/(f + (1 − f)/p), ajustada por mínimos cuadrados "
           "con todos los p."),
         tabla("t_escalabilidad", ["Experimento", f"T({p0}) (s)", f"T({pmax}) (s)", f"S({pmax})", f"E({pmax})",
                                   "f Amdahl", "S máx = 1/f"], filas_t, [6.0, 1.7, 1.8, 1.4, 1.4, 1.8, 2.1],
               f"Tiempo medio con {p0} y {pmax} hilos, speedup, eficiencia y fracción serie estimada.", fuente=8)]
    fm = esc.get("formatos") or {}
    vol = esc.get("volumen") or {}
    ruta = fig_escalabilidad()
    if ruta:
        pie_der = ""
        if fm:
            pie_der = (f" Derecha: tiempo medio de la consulta de E2 con 1 y {fm['cores']} hilos según el formato"
                       + (f" (rechazados es otro fichero, de {n(fm['filas']['csv_rechazados'])} filas)"
                          if "csv_rechazados" in fm.get("filas", {}) else "") + ".")
        H.append(figura("f_escalabilidad", ruta, "Izquierda: speedup de cada experimento frente al ideal (la diagonal "
                                               "S = p se recorta en el borde superior del eje)." + pie_der, 16.5))

    # Interpretación condicional (todas las cifras salen de resultados/; solo la semana 8 es un dato externo)
    textos = []
    fijo = vol.get("fijo_s")
    t8 = 8 if 8 in next(iter(series.values()))["cores"] else None
    escalables = [s for k, s in series.items() if k != ("E2", "csv_gz")]
    cs, e1 = series.get(("E2", "csv")), series.get(("E1", "csv"))
    if escalables:
        mejor = max(escalables, key=lambda s: s["speedup"][-1])
        peor = min(escalables, key=lambda s: s["speedup"][-1])
        nombre = lambda s: NOMBRE_TEXTO.get((s["experimento"], s["formato"]), s["descripcion"])
        txt = (f"El mayor speedup con {pmax} hilos corresponde a {nombre(mejor)} ({d(mejor['speedup'][-1], 1)}, "
               f"eficiencia {d(mejor['eficiencia'][-1], 2)}) y, "
               + ("sin contar el .gz, " if ("E2", "csv_gz") in series else "")
               + f"el menor a {nombre(peor)} ({d(peor['speedup'][-1], 1)}, véanse {ref('t_escalabilidad')} y "
               f"{ref('f_escalabilidad')}). Como en la semana 8, ninguno se acerca al ideal: el arranque de cada trabajo, "
               "la planificación, la recogida de resultados en el driver y los shuffles son serie"
               + (f", cada consulta paga un coste fijo de unos {d(fijo, 1)} s (la ordenada en el origen de E4)"
                  if fijo else "")
               + (f" y por encima de {fis} hilos se comparten los núcleos físicos (SMT)" if fis and pmax > fis else "")
               + ".")
        # efecto de 8 a pmax hilos (SMT)
        if t8 and pmax > 8:
            i8 = lambda s: s["cores"].index(8)
            mejoran = {k: s for k, s in series.items() if s["t_medio"][-1] < 0.98 * s["t_medio"][i8(s)]}
            if mejoran:
                k_ej, s_ej = max(mejoran.items(), key=lambda kv: kv[1]["t_medio"][i8(kv[1])] / kv[1]["t_medio"][-1])
                ej = f"{nombre(s_ej)} pasa de {d(s_ej['t_medio'][i8(s_ej)], 1)} a {d(s_ej['t_medio'][-1], 1)} s"
                quien = ("las fases que leen y convierten CSV" if set(mejoran) <= SERIES_CSV
                         else lista_es([nombre(s) for s in mejoran.values()]))
                resto = [k for k in series if k not in mejoran]
                txt += (f" De 8 a {pmax} hilos solo mejoran {quien} ({ej})"
                        + (". El resto, incluidos los modelos y las consultas sobre Parquet, tarda lo mismo o algo más "
                           f"con {pmax}." if resto else "."))
        txt += (" Cuanto más trabajo paralelo hay por tarea (más filas y más columnas que convertir), menor es la "
                "fracción serie y mejor escala.")
        if cs:
            txt += (f" En la semana 8 un groupBy sobre {d(SEMANA8['gb'], 1)} GB llegó a S(16) ≈ {d(SEMANA8['s16'], 1)} "
                    f"(f ≈ {d(SEMANA8['f'], 2)}). Aquí la consulta sobre CSV llega a {d(cs['speedup'][-1], 1)} "
                    f"(f = {d(cs['f_amdahl'], 2)})"
                    + (f" y la limpieza a {d(e1['speedup'][-1], 1)} (f = {d(e1['f_amdahl'], 2)})" if e1 else "") + ".")
        textos.append(txt)
    gz = series.get(("E2", "csv_gz"))
    if gz:
        txt = (f"El CSV comprimido en .gz no escala (S({pmax}) = {d(gz['speedup'][-1], 2)}): gzip no es divisible, así que "
               "Spark lee y descomprime todo el fichero en una sola tarea y los demás hilos esperan.")
        if cs:
            txt += (f" Con el CSV descomprimido la misma consulta pasa de {d(cs['t_medio'][0], 1)} a "
                    f"{d(cs['t_medio'][-1], 1)} s. Con el .gz pasa de {d(gz['t_medio'][0], 1)} a {d(gz['t_medio'][-1], 1)} s. "
                    "Ocupa menos disco, pero impide el paralelismo.")
        textos.append(txt)
    pq = series.get(("E2", "parquet_crudo"))
    if pq and cs and pq["cores"][0] == 1 and cs["cores"][0] == 1:
        r1 = cs["t_medio"][0] / pq["t_medio"][0]
        r16 = cs["t_medio"][-1] / pq["t_medio"][-1]
        b = fm.get("bytes", {})
        txt = ("Con 1 hilo, la consulta sobre el Parquet crudo (mismas filas y columnas que el CSV) es "
               + (f"{d(r1, 1)} veces más rápida que sobre el CSV" if r1 >= 1.1 else "casi igual de rápida que sobre el CSV")
               + f" ({d(pq['t_medio'][0], 1)} frente a {d(cs['t_medio'][0], 1)} s): Parquet es columnar y comprimido"
               + (f" ({n(b['parquet_crudo'] / 1e6)} MB en disco frente a {n(b['csv'] / 1e6)} MB del CSV)"
                  if "parquet_crudo" in b and "csv" in b else "")
               + " y solo lee las cinco columnas que usa la consulta.")
        if 0.9 < r16 < 1.1:
            txt += (f" Con {pmax} hilos tardan casi lo mismo ({d(pq['t_medio'][-1], 1)} y {d(cs['t_medio'][-1], 1)} s)"
                    + (f", porque las dos se acercan al coste fijo de unos {d(fijo, 1)} s por consulta" if fijo else "")
                    + ".")
        elif r16 >= 1.1:
            txt += (f" Con {pmax} hilos sigue siendo {d(r16, 1)} veces más rápida ({d(pq['t_medio'][-1], 1)} frente a "
                    f"{d(cs['t_medio'][-1], 1)} s).")
        if pq["speedup"][-1] < cs["speedup"][-1]:
            txt += (f" Sobre Parquet queda tan poco trabajo que el speedup es menor ({d(pq['speedup'][-1], 1)} frente a "
                    f"{d(cs['speedup'][-1], 1)} del CSV): es la ley de Amdahl, no un defecto del formato.")
        textos.append(txt)
    rech = series.get(("E2", "csv_rechazados"))
    if rech:
        txt = (f"La consulta sobre los {n(rech['filas'])} rechazados (el fichero mayor, {n(rech['bytes'] / 1e6)} MB) "
               f"tarda {d(rech['t_medio'][0], 1)} s con {rech['cores'][0]} hilo{'s' if rech['cores'][0] > 1 else ''} y "
               f"{d(rech['t_medio'][-1], 1)} s con {rech['cores'][-1]} (S = {d(rech['speedup'][-1], 1)}).")
        if escalables and rech is mejor:
            txt += (" Es la que mejor escala: tiene muchas filas y pocas columnas, y casi todo el trabajo es leer y "
                    f"convertir texto, que se reparte por igual entre las {cfg.get('particiones', 16)} tareas. Frente a "
                    f"más de {int(rech['t_medio'][0] // 10 * 10)} s de trabajo, el coste fijo apenas pesa.")
        textos.append(txt)
    modelos = [series[k] for k in (("E3", "LR"), ("E3", "GBT")) if k in series]
    if modelos:
        nom = lambda s: "la regresión logística" if s["formato"] == "LR" else "GBT"
        txt = "En el entrenamiento (E3) " + lista_es(
            f"{nom(s)} pasa de {d(s['t_medio'][0] / 60, 1)} a {d(s['t_medio'][-1] / 60, 1)} minutos "
            f"(S = {d(s['speedup'][-1], 1)})" for s in modelos)
        if t8 and pmax > 8 and all(s["t_medio"][s["cores"].index(8)] < s["t_medio"][-1] for s in modelos):
            txt += (f". {'Los dos son' if len(modelos) > 1 else 'Es'} algo más rápido{'s' if len(modelos) > 1 else ''} "
                    f"con 8 hilos que con {pmax} ("
                    + lista_es(f"{d(s['t_medio'][s['cores'].index(8)], 1)} frente a {d(s['t_medio'][-1], 1)} s"
                               for s in modelos) + ")")
        txt += "."
        fe = fases_e3()
        filas_f = []
        for s in modelos:
            f = fe.get(s["formato"], {})
            if 1 in f and pmax in f and all(k in f[1] for k in ("lectura_y_particion", "preparacion", "entrenamiento")):
                filas_f.append((s, f[1], f[pmax]))
        if filas_f:
            sp = lambda a, b, k: a[k] / b[k] if b[k] else float("nan")
            lect1 = [a["lectura_y_particion"] for _, a, _ in filas_f]
            lectp = [b["lectura_y_particion"] for _, _, b in filas_f]
            s_lect = [sp(a, b, "lectura_y_particion") for _, a, b in filas_f]
            peso = [b["lectura_y_particion"] / s["t_medio"][-1] for s, _, b in filas_f]
            rango = lambda v, dec=0: (d(min(v), dec) if round(min(v), dec) == round(max(v), dec)
                                      else f"{d(min(v), dec)} a {d(max(v), dec)}")
            if max(s_lect) < 1.3:
                pmin, pmx = round(100 * min(peso)), round(100 * max(peso))
                cuota = f"entre un {pmin} % y un {pmx} %" if pmin != pmx else f"un {pmin} %"
                txt += (" El freno es la primera fase, leer el Parquet, repartirlo y cachear entrenamiento y test: "
                        f"tarda {rango(lect1)} s con 1 hilo y {rango(lectp)} s con {pmax}, así que apenas baja con más "
                        f"hilos y supone {cuota} del tiempo con {pmax}.")
            s_prep = [sp(a, b, "preparacion") for _, a, b in filas_f]
            txt += (f" La preparación del Pipeline (Imputer, StringIndexer, escalado) escala {rango(s_prep, 1)} veces y "
                    "el entrenamiento en sí " + lista_es(
                        f"{d(sp(a, b, 'entrenamiento'), 1)} veces {'la regresión logística' if s['formato'] == 'LR' else 'GBT'}"
                        for s, a, b in filas_f) + ".")
            gbt = [(s, a, b) for s, a, b in filas_f if s["formato"] == "GBT"]
            lr = [(s, a, b) for s, a, b in filas_f if s["formato"] == "LR"]
            if gbt and lr and sp(gbt[0][1], gbt[0][2], "entrenamiento") > sp(lr[0][1], lr[0][2], "entrenamiento"):
                txt += (" Aunque GBT es secuencial entre árboles (cada uno corrige al anterior), dentro de cada árbol "
                        "reparte el cálculo de las divisiones entre todas las tareas y tiene más trabajo que repartir.")
        textos.append(txt)
    if vol and vol.get("ratio_tiempo_max") and 1.0 in vol["factores"]:
        vmax = vol["factores"][-1]
        txt = (f"Al multiplicar los datos por {d(vmax, 0)} (E4, {vol['cores']} hilos, hasta {n(vol['filas'][-1])} filas), "
               f"el tiempo se multiplica por {d(vol['ratio_tiempo_max'], 1)}.")
        rf = vol["filas"][-1] / vol["filas"][0]
        rt = vol["t_medio"][-1] / vol["t_medio"][0]
        txt += (f" Del menor al mayor volumen hay {d(rf, 0)} veces más filas (de {n(vol['filas'][0])} a "
                f"{n(vol['filas'][-1])}) y el tiempo "
                + ("solo se duplica" if 1.9 <= rt < 2.1 else f"se multiplica por {d(rt, 1)}")
                + f" (de {d(vol['t_medio'][0], 1)} a {d(vol['t_medio'][-1], 1)} s)")
        if vol.get("fijo_s") is not None and vol.get("por_volumen_s") is not None:
            txt += (f": un coste fijo de unos {d(vol['fijo_s'], 1)} s más {d(vol['por_volumen_s'], 1)} s por cada vez el "
                    "volumen original")
        txt += (". Crece menos que el volumen porque el coste fijo se reparte entre más filas, lo esperable en un "
                "sistema que escala con los datos (los volúmenes mayores que 1 repiten los mismos ficheros, que ya están "
                "en la caché de disco)." if rt < rf * 0.9 else
                ". Crece en proporción al volumen, lo esperable cuando el trabajo domina sobre el coste fijo.")
        textos.append(txt)
    H += [P(t) for t in textos]
    return H


figs = dict(flujo=fig_flujo(), recuentos=fig_recuentos(), censura=fig_censura(), eda=fig_eda(),
            rechazados=fig_rechazados(), fuga=fig_fuga(), pesos=fig_pesos(), roc=fig_roc(),
            comparativa=fig_comparativa(), importancia=fig_importancia())

# ---------------------------------------------------------------------------
# Estilos del PDF
# ---------------------------------------------------------------------------
ss = getSampleStyleSheet()
CUERPO = ParagraphStyle("cuerpo", parent=ss["BodyText"], fontName="Helvetica", fontSize=11, leading=15,
                        alignment=TA_JUSTIFY, spaceAfter=6, allowWidows=0, allowOrphans=0)
VINETA = ParagraphStyle("vineta", parent=CUERPO, leftIndent=14, bulletIndent=4, spaceAfter=3)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, spaceBefore=10, spaceAfter=8,
                    textColor=colors.HexColor("#1f3b63"), keepWithNext=1)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12, spaceBefore=8, spaceAfter=5,
                    textColor=colors.HexColor("#1f3b63"), keepWithNext=1)
PIE = ParagraphStyle("pie", parent=CUERPO, fontSize=9, leading=11, alignment=TA_CENTER, textColor=colors.HexColor("#555555"),
                     spaceBefore=2, spaceAfter=10)
PIE_TABLA = ParagraphStyle("pie_tabla", parent=PIE, spaceAfter=4)
CELDA = ParagraphStyle("celda", parent=CUERPO, fontSize=8.5, leading=10.5, alignment=0, spaceAfter=0)
CELDA_B = ParagraphStyle("celda_b", parent=CELDA, fontName="Helvetica-Bold")
CODIGO = ParagraphStyle("codigo", parent=CUERPO, fontName="Courier", fontSize=8.3, leading=10.3, alignment=0,
                        backColor=colors.HexColor("#f4f6f9"), borderPadding=5, leftIndent=6, rightIndent=6, spaceBefore=4,
                        spaceAfter=10)
PENDIENTE = ParagraphStyle("pendiente", parent=CUERPO, backColor=colors.HexColor("#fff4c2"),
                           borderColor=colors.HexColor("#d9a400"), borderWidth=0.8, borderPadding=6, leftIndent=6,
                           rightIndent=6, spaceBefore=6, spaceAfter=12)

# Numeración automática: el contenido se construye dos veces; la primera pasada asigna los números
# de figuras y tablas, y la segunda los usa en las referencias del texto (también hacia delante).
REFS = {}
contador = {"tabla": 0, "figura": 0}
nuevos_refs = {}


def ref(clave):
    return REFS.get(clave, "??")


def P(texto):
    return Paragraph(texto, CUERPO)


def vinetas(items):
    return [Paragraph(t, VINETA, bulletText="•") for t in items]


def figura(clave, ruta, pie, ancho=16.5):
    contador["figura"] += 1
    nuevos_refs[clave] = f"Figura {contador['figura']}"
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(ruta).getSize()
    img = Image(ruta, width=ancho * cm, height=ancho * cm * h / w)
    return KeepTogether([img, Paragraph(f"<b>Figura {contador['figura']}.</b> {pie}", PIE)])


def tabla(clave, cabecera, filas, anchos, pie, fuente=8.5):
    contador["tabla"] += 1
    nuevos_refs[clave] = f"Tabla {contador['tabla']}"
    c = ParagraphStyle(f"c{fuente}", parent=CELDA, fontSize=fuente, leading=fuente + 2)
    cb = ParagraphStyle(f"cb{fuente}", parent=c, fontName="Helvetica-Bold")
    datos = [[Paragraph(str(x), cb) for x in cabecera]] + [[Paragraph(str(x), c) for x in f] for f in filas]
    t = Table(datos, colWidths=[a * cm for a in anchos], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe8f5")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c4d6")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fc")]),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return KeepTogether([Paragraph(f"<b>Tabla {contador['tabla']}.</b> {pie}", PIE_TABLA), t, Spacer(1, 10)])


def seccion(titulo):
    """Título de sección con salto condicional para no dejarlo huérfano al final de página."""
    return [CondPageBreak(4.5 * cm), Paragraph(titulo, H1)]


def subseccion(titulo):
    return [CondPageBreak(3.5 * cm), Paragraph(titulo, H2)]


def pie_pagina(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(2 * cm, 1.2 * cm, f"{AUTOR} · {ASIGNATURA}")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Página {doc.page}")
    canvas.restoreState()


# ---------------------------------------------------------------------------
# Datos derivados para el texto
# ---------------------------------------------------------------------------
g = {r["grade"]: float(r["tasa_impago_pct"]) for r in tasa_grade}
imp_gbt = [r for r in importancias if r["modelo"] == "GBT"]
tot_imp = sum(float(r["importancia_o_coeficiente"]) for r in imp_gbt) or 1
top_gbt = imp_gbt[:5]
peso_top = 100 * sum(float(r["importancia_o_coeficiente"]) for r in top_gbt) / tot_imp
nombres_gbt = [r["variable"] for r in imp_gbt]
pos_state = nombres_gbt.index("addr_state") + 1 if "addr_state" in nombres_gbt else None
auc_state = next((float(r["auc_simetrico"]) for r in auc_var if r["variable"] == "addr_state"), None)
rank_state = [r["variable"] for r in auc_var].index("addr_state") + 1 if auc_state else None
lr_coef = sorted([r for r in importancias if r["modelo"] == "LogisticRegression"],
                 key=lambda r: -abs(float(r["importancia_o_coeficiente"])))
lr_top = [r["variable"] for r in lr_coef[:4]]
coef_lr = {r["variable"]: float(r["importancia_o_coeficiente"]) for r in lr_coef}
lr_tiene_grade = any(r["variable"].startswith("grade_") for r in lr_coef)
fb = B[mejor_b]
tn, fp, fn_, tp = (int(fb[k]) for k in ("tn", "fp", "fn", "tp"))
if rech_anio:
    max_aprob = max(rech_anio, key=lambda r: float(r["tasa_aprobacion_pct"]))
    ult = rech_anio[-1]
    hasta15 = [float(r["tasa_aprobacion_pct"]) for r in rech_anio if int(r["anio"]) <= 2015]
pur_ok = sorted([r for r in tasa_purpose if int(r["n"]) >= 1000], key=lambda r: -float(r["tasa_impago_pct"]))
acc_sin = [float(A_sin[m]["accuracy"]) for m in MODELOS]
rec_sin_min = min(MODELOS, key=lambda m: float(A_sin[m]["recall_1"]))
rec_sin_mins = [m for m in MODELOS if round(float(A_sin[m]["recall_1"]), 3) == round(float(A_sin[rec_sin_min]["recall_1"]), 3)]
rec_sin_min_txt = lista_es(NOMBRE_CORTO[m] for m in rec_sin_mins)
rec_con = [float(A_con[m]["recall_1"]) for m in MODELOS]
dif_pesos = {m: float(A_con[m]["auc_roc"]) - float(A_sin[m]["auc_roc"]) for m in MODELOS}
suben_pesos = [m for m in MODELOS if dif_pesos[m] >= 0.005]
iguales_pesos = [m for m in MODELOS if abs(dif_pesos[m]) < 0.005]
bajan_pesos = [m for m in MODELOS if dif_pesos[m] <= -0.005]
ganancia_tuning = {m: auc(B[m]) - float(A_con[m]["auc_roc"]) for m in MODELOS}
lr_reg = mejores_b.get("LogisticRegression", {}).get("regParam")
dif_lr = auc(B[mejor_b]) - auc(B["LogisticRegression"])
lift_pr = float(fb["auc_pr"]) / (tasa_test_b / 100)
superan_c = [m for m in MODELOS if auc(Cm[m]) > ref_c]
distintos_c = [m for m in MODELOS if mejores_c.get(m) != mejores_b.get(m)]
pr_c = {m: float(Cm[m]["auc_pr"]) for m in MODELOS}
cens_1213 = [r for r in cens if r["anio"] in ("2012", "2013")]
c16 = next((r for r in cens_todos if r["anio"] == "2016"), None)
pct_no_term = 100 * (1 - tot_terminados / tot_emitidos)
motivos = [
    "<b>Tamaño y fuente externa.</b> Dos ficheros de Kaggle que suman unos 3,5 GB y casi 30 millones de filas.",
    "<b>Problema real y fácil de explicar.</b> El riesgo de crédito es un caso de uso clásico del machine "
    "learning en banca, con una métrica de negocio clara.",
    "<b>Datos reales y sucios.</b> Filas basura, formatos de texto, nulos con significado, columnas que solo "
    "existen en algunos años y, sobre todo, columnas que revelan el resultado (fuga de información). La "
    "limpieza tiene contenido propio, a diferencia de un dataset ya preparado en formato LIBSVM.",
    "<b>Juego para las dos APIs.</b> Columnas categóricas y numéricas variadas para el análisis con DataFrames, "
    "un segundo fichero (rechazados) para uniones y comparación, y una clasificación binaria desbalanceada "
    "para SparkML que conecta con lo visto en la semana 9.",
    "<b>Preferencia personal.</b> Sigue la línea del trabajo de la primera parte de la asignatura, en el que se "
    "realizó una web semántica que contenía información técnica, compañías e incidentes de hackeos y estafas de criptomonedas.",
]


# ---------------------------------------------------------------------------
# Contenido
# ---------------------------------------------------------------------------
def construir():
    contador.update(tabla=0, figura=0)
    nuevos_refs.clear()
    H = []

    # Portada
    H += [Spacer(1, 4.5 * cm),
          Paragraph("Predicción del impago en préstamos de Lending Club con Apache Spark",
                    ParagraphStyle("titulo", parent=H1, fontSize=22, leading=27, alignment=TA_CENTER)),
          Spacer(1, 0.6 * cm),
          Paragraph("Trabajo final de la parte de procesamiento de datos escalable (Big Data)",
                    ParagraphStyle("sub", parent=CUERPO, fontSize=13, alignment=TA_CENTER)),
          Spacer(1, 3 * cm),
          Paragraph(f"<b>{AUTOR}</b>", ParagraphStyle("autor", parent=CUERPO, fontSize=13, alignment=TA_CENTER)),
          Spacer(1, 0.3 * cm),
          Paragraph(f"{ASIGNATURA}<br/>{MASTER}<br/>{FECHA}", ParagraphStyle("asig", parent=CUERPO, alignment=TA_CENTER)),
          PageBreak()]

    # 1. Descripción
    H += [*seccion("1. Descripción del trabajo"),
          P("Lending Club fue una plataforma estadounidense de préstamos entre particulares (P2P): una persona solicitaba "
            "un préstamo, Lending Club evaluaba su riesgo y le asignaba una nota (de A a G) y un tipo de interés, y "
            "otros particulares aportaban el dinero con el objetivo de cobrar intereses sobre el préstamo. A cambio, "
            "esos inversores corrían el riesgo de que el prestatario dejara de pagar."),
          P("Este trabajo trata de responder a la pregunta: <b>¿se puede predecir, en el momento de la solicitud, si un "
            f"préstamo dejará de pagarse en sus primeros {H_MESES} meses?</b> Para responderla se procesa con Apache "
            f"Spark el histórico público de préstamos de Lending Club ({n(filas_datos)} préstamos concedidos, 151 "
            f"columnas, 1,7 GB) y el de solicitudes rechazadas ({n(27648741)} filas, 1,8 GB), usando las dos APIs "
            "vistas en la asignatura:"),
          *vinetas([
              "<b>API de DataFrames</b> para la carga con esquema, el perfil de calidad, la limpieza, la construcción de "
              "la etiqueta, el análisis exploratorio (agregaciones, funciones de ventana y uniones) y la comparación "
              "entre solicitudes aprobadas y rechazadas.",
              "<b>API de machine learning (SparkML)</b> para preparar las características, entrenar y ajustar cuatro "
              "clasificadores (regresión logística, árbol de decisión, Random Forest y GBT), tratar el desbalanceo de "
              "clases y evaluarlos en una partición aleatoria y en otra temporal (entrenamiento con 2012-2015 y "
              "prueba con 2016).",
          ]),
          P("Como referencia que batir se usa la propia nota de riesgo de Lending Club (<i>sub_grade</i>): un modelo solo "
            "aporta valor si ordena el riesgo mejor que la nota que ya asignaba la plataforma."),
          ]

    # 2. Por qué
    H += [*seccion("2. Por qué se ha elegido"),
          P("El enunciado valora especialmente los trabajos con datos de fuentes externas (UCI, Kaggle) y, sobre todo, "
            "los de gran tamaño. Antes de decidir se compararon varias opciones: accidentes de tráfico en EE. UU. "
            "(Kaggle, 7,7 millones de filas), retrasos de vuelos, viajes de taxi de Nueva York, los datasets HIGGS y "
            "SUSY de UCI, Covertype y los propios delitos de Chicago de la semana 8. Se eligió Lending Club por "
            f"{NUMEROS.get(len(motivos), len(motivos))} motivos:"),
          *vinetas(motivos),
          ]

    # 3. Fuentes de datos
    H += [*seccion("3. Fuentes de datos"),
          P("Los datos proceden del dataset <i>Lending Club Loan Data</i> publicado en Kaggle "
            "(kaggle.com/datasets/wordsforthewise/lending-club), que recopila los ficheros trimestrales que Lending Club "
            "publicó hasta finales de 2018, cuando dejó de hacerlo. El significado de cada columna se tomó del "
            "diccionario de datos oficial de Lending Club (<i>LCDataDictionary</i>), que acompaña al dataset."),
          tabla("t_ficheros", ["Fichero", "Contenido", "Filas", "Columnas", "Tamaño"],
                [["accepted_2007_to_2018Q4.csv", "Préstamos concedidos, con su estado al corte (loan_status)",
                  f"{n(filas_leidas)} ({n(filas_datos)} préstamos y {n(filas_basura)} filas basura)", "151", "1,7 GB"],
                 ["rejected_2007_to_2018Q4.csv", "Solicitudes rechazadas, sin resultado", n(27648741), "9", "1,8 GB"]],
                [5.0, 4.5, 3.4, 1.8, 1.6], "Ficheros utilizados (CSV descomprimidos).", fuente=8),
          P("Kaggle distribuye los ficheros también comprimidos en <i>gzip</i> (390 MB y 255 MB). Se trabaja con los CSV "
            "descomprimidos porque un fichero <i>gzip</i> no se puede dividir: Spark tendría que leerlo entero con una "
            "sola tarea, mientras que el CSV plano se reparte en bloques de 128 MB que se leen en paralelo."),
          P(f"El fichero de concedidos refleja el estado de cada préstamo en {mes_anio(etq['corte'])}, la fecha del "
            f"último pago registrado. En ese momento el {pct(pct_no_term, 0)} de los préstamos seguía en curso "
            "(<i>Current</i>, <i>In Grace Period</i> o <i>Late</i>), y esa proporción crece mucho en los años "
            f"recientes. Por eso la etiqueta no puede ser simplemente \"acabó impagado\": se define a horizonte fijo "
            f"(impago en los primeros {H_MESES} meses) sobre los préstamos que se han podido observar al menos "
            f"{H_MESES} + {MARGEN} meses, como se explica en el apartado 4.3."),
          ]

    # 4. Implementación
    filas_rejilla = []
    for m in MODELOS:
        filas_rejilla.append([NOMBRE_CORTO[m], rejilla_txt("B", m), str(n_comb("B", m)),
                              "25 %" if m in ("RandomForest", "GBT") else "100 %"])
    H += [*seccion("4. Implementación"),
          *subseccion("4.1 Entorno y organización del código"),
          P("Todo se ejecuta con Apache Spark 4.2.1 (PySpark) en modo local en un portátil con Windows 11, procesador "
            "AMD Ryzen 7 5700U (8 núcleos y 16 hilos) y 15,4 GB de RAM. En modo local el <i>driver</i> también ejecuta "
            "las tareas, así que se reservan 10 GB con <i>spark.driver.memory</i> y se usan los 16 hilos "
            "(<i>local[*]</i>)."),
          P(("El código se entrega en seis scripts que se ejecutan en orden y en un notebook que reúne el proceso de "
             "los cuatro primeros (01 a 04) con explicaciones y gráficas. El experimento de escalabilidad (05 y 06) solo "
             "está en scripts, porque cada medición necesita un proceso Spark nuevo." if esc else
             "El código se entrega de dos formas equivalentes: cuatro scripts que se ejecutan en orden y un notebook "
             "que reúne todo el proceso con explicaciones y gráficas.") + " Todos los resultados se escriben en la carpeta "
            f"<i>resultados/</i>, de la que se generan las tablas y figuras de este informe ({ref('f_flujo')})."),
          tabla("t_codigo", ["Fichero", "Qué hace"],
                [["01_perfil.py", "Perfil del CSV original: nulos, valores distintos, valores más frecuentes, estados de los préstamos y filas basura"],
                 ["02_limpieza.py", "Limpieza con esquema declarado, conversión de tipos con control de errores, etiqueta a "
                                    f"{H_MESES} meses, reglas de filas, imputaciones, validaciones con assert y escritura a Parquet"],
                 ["03_fuga.py", "Prueba de fuga de información: AUC de cada variable por separado y control positivo"],
                 ["04_modelos.py", "SparkML: referencia, experimentos A (por defecto, con y sin pesos), B (ajuste de "
                                   "hiperparámetros) y C (partición temporal con validación temporal)"],
                 *([["05_escalabilidad.py", "Escalabilidad: speedup con 1 a 16 hilos de la limpieza, de una consulta "
                                            "sobre cinco formatos y del entrenamiento, y efecto del volumen (apartado 5.10)"],
                    ["06_graficas_escalabilidad.py", "Tablas, speedup, eficiencia, ajuste de Amdahl y figuras del "
                                                     "experimento de escalabilidad"]] if esc else []),
                 ["Lending_Club_Spark.ipynb", ("Lo mismo que 01 a 04" if esc else "Todo lo anterior")
                  + " más el análisis exploratorio y el de rechazados, con gráficas"],
                 ["informe.py", "Genera este informe a partir de resultados/"]],
                [5.0, 11.4], "Organización del código."),
          figura("f_flujo", figs["flujo"], "Flujo del trabajo: de los CSV originales a los resultados y el informe.", 15),
          Paragraph("El código completo está disponible en el repositorio: " +
                    (f"<link href='{URL_REPO}' color='blue'>{URL_REPO}</link>" if URL_REPO else
                     "<font backColor='#fff4c2'><b>[URL del repositorio: PENDIENTE DE COMPLETAR]</b></font>") + ".",
                    CUERPO),
          *subseccion("4.2 Carga y conversión de tipos"),
          P("El CSV se lee con un esquema declarado en el que todas las columnas son texto, y después se convierte cada "
            "una al tipo correcto. Así se controla cada conversión en lugar de fiarse de <i>inferSchema</i>, que además "
            "obliga a leer el fichero una vez más (en la semana 8 se midió que declarar el esquema ahorra entre un 18 y "
            "un 39 % del tiempo). Spark 4 activa por defecto el modo ANSI, en el que un <i>cast</i> inválido lanza una "
            "excepción, por eso se usa <i>try_cast</i> y <i>try_to_timestamp</i>, que devuelven nulo, y se cuenta "
            "cuántos valores no nulos se han convertido en nulos:"),
          Paragraph("fallos = df.filter(F.col(\"term_txt\").isNotNull() &amp; F.col(\"term_months\").isNull()).count()"
                    "<br/>assert fallos == 0", CODIGO),
          P("Hubo que convertir el plazo (\" 36 months\"), la antigüedad laboral (\"&lt; 1 year\", \"10+ years\") y "
            f"las fechas en formato \"Dec-2015\". El resultado fueron {n(fallos_conv)} conversiones fallidas en las "
            f"{n_conv} columnas convertidas."),
          *subseccion("4.3 Limpieza y etiqueta"),
          P(f"De las 151 columnas se conservan {n_features} variables predictoras ({len(cols_finales['categoricas'])} "
            f"categóricas y {len(cols_finales['numericas'])} numéricas). Cada columna recibe una decisión justificada:"),
          *vinetas([
              f"<b>Fuga de información ({n_fuga} columnas eliminadas).</b> Todo lo que solo se conoce después de "
              "conceder el préstamo: pagos y saldos (<i>total_pymnt</i>, <i>out_prncp</i>, <i>total_rec_*</i>), "
              "recobros (<i>recoveries</i>), el último FICO consultado, y los programas de reestructuración "
              "(<i>hardship_*</i>, <i>settlement_*</i>). Si el modelo las viera acertaría por mirar el final, no por "
              "predecirlo. Tres de ellas (<i>last_pymnt_d</i>, <i>total_rec_prncp</i> y <i>total_rec_int</i>) se "
              "leen solo para fechar el impago y se eliminan justo después, y un <i>assert</i> comprueba que no llegan "
              "a las variables.",
              f"<b>Otras {n_elim} columnas eliminadas.</b> Identificadores y texto libre, columnas constantes o "
              "redundantes, columnas con más del 50 % de nulos, columnas que solo existen desde finales de 2015 y los "
              "campos del co-solicitante.",
          ]),
          P(f"<b>Etiqueta: impago en los primeros {H_MESES} meses.</b> Un préstamo es positivo (1) si su estado al corte "
            "es <i>Charged Off</i>, <i>Default</i>, <i>Does not meet the credit policy. Status:Charged Off</i> (préstamos "
            "antiguos que no cumplían la política de crédito vigente después y que también acabaron impagados) o "
            f"<i>Late (31-120 days)</i>, y además el impago ocurrió antes del mes {H_MESES}. En cualquier otro caso es "
            "0. El mes del impago se estima como el menor entre los meses hasta el último pago y el número de cuotas "
            "pagadas (lo cobrado dividido por la cuota), porque tras el impago algunos préstamos registran pagos de un "
            "acuerdo de recobro que retrasan la fecha del último pago. Solo entran los préstamos emitidos hasta "
            f"{mes_anio(etq['fecha_max_emision'])}: {H_MESES} meses de horizonte más {MARGEN} de margen, para que "
            "un impago reciente haya tenido tiempo de pasar a <i>Charged Off</i>. Así entran también los préstamos "
            f"todavía en curso ({n(etq['current_incluidos'])} <i>Current</i>, que ya han superado el mes {H_MESES} sin "
            "impagar), y la fecha de corte se calcula de los propios datos:"),
          Paragraph("corte = max(last_pymnt_d)  # " + etq["corte"] + "<br/>"
                    "d = least(coalesce(months_between(last_pymnt_d, issue_d), 0),<br/>"
                    "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;round((total_rec_prncp + total_rec_int) / installment))<br/>"
                    f"df = df.filter(issue_d &lt;= add_months(corte, -{H_MESES + MARGEN}))<br/>"
                    f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;.withColumn(\"label\", (loan_status.isin(malos) &amp; (d &lt; {H_MESES})).cast(\"int\"))",
                    CODIGO),
          P(f"Es la forma habitual de definir el impago en riesgo de crédito: la probabilidad de impago (PD) de Basilea "
            f"se mide a 12 meses, aquí se usan {H_MESES} para tener suficientes impagos. La alternativa de usar solo los "
            "préstamos terminados sesga la etiqueta (apartado 5.2)."),
          P(f"Las reglas de filas se decidieron a partir del perfil. La {ref('t_recuentos')} recoge cuántas filas elimina "
            "cada paso y por qué. Algunas anomalías aparentes, como ratios de deuda de 999 o ingresos de 0, resultaron "
            "ser todas solicitudes conjuntas, para las que se usan las columnas del hogar (<i>dti_joint</i>, "
            "<i>annual_inc_joint</i>) en lugar de descartarlas."),
          tabla("t_recuentos", ["Paso", "Filas tras el paso", "Descartadas", "Motivo"],
                [[r["paso"], n(r["filas"]), n(r["descartadas"]), r["motivo"]] for r in recuentos],
                [3.8, 2.4, 2.4, 7.8], "Recuento de filas en cada paso de la limpieza."),
          P("Los nulos que quedan solo se imputan en la limpieza cuando tienen un significado claro (por ejemplo, el uso "
            "de tarjeta nulo cuando el límite de tarjeta es 0 significa \"sin tarjeta\" y se imputa 0), y la antigüedad "
            "laboral desconocida se marca con una columna indicadora. La única imputación estadística (mediana de "
            "<i>mths_since_recent_bc</i>) se hace con <i>Imputer</i> dentro del <i>Pipeline</i> de los modelos, "
            "ajustado solo con el entrenamiento de cada experimento. Antes de escribir el resultado se comprueba con "
            "<i>assert</i> que no queda ningún nulo ni NaN inesperado, que el identificador es único, que los valores "
            "están en rangos válidos (FICO entre 300 y 850, plazo de 36 o 60 meses...), que la tasa de impago está en "
            "el rango esperado y que crece de forma monótona de la nota A a la G. La tabla limpia se guarda en Parquet: "
            "formato columnar, comprimido y con el esquema incluido, de modo que el análisis y los modelos no repiten "
            "la limpieza."),
          *subseccion("4.4 Análisis con DataFrames"),
          P("El análisis exploratorio se calcula entero en Spark y al <i>driver</i> solo llegan resultados agregados: "
            "<i>groupBy</i> con agregaciones para las tasas de impago, funciones de ventana (<i>lag</i> para el "
            "crecimiento interanual y <i>rank</i> con suma acumulada para el peso de cada estado) e histogramas por "
            "tramos. Para comparar aprobados y rechazados, las columnas comunes de los dos ficheros (importe, fecha, ratio "
            "de deuda, estado y antigüedad laboral) se transforman a un esquema común y se unen con "
            "<i>unionByName</i>, añadiendo una columna que indica si la solicitud se aprobó."),
          *subseccion("4.5 Prueba de fuga"),
          P("Como red de seguridad, se calcula el AUC que consigue cada variable por sí sola, con la misma partición que "
            "el experimento B (umbrales con el entrenamiento y AUC en el test). Ninguna variable conocida al solicitar "
            "el préstamo debería separar casi perfectamente los impagos, así que se marca como sospechosa cualquiera que "
            "supere un AUC de 0,75. Como control, se repite la prueba con algunas columnas eliminadas por fuga para "
            "comprobar que la prueba las habría detectado."),
          *subseccion("4.6 Modelos con SparkML"),
          P("Las características se preparan en un <i>Pipeline</i> ajustado solo con el conjunto de entrenamiento: "
            "<i>Imputer</i> (mediana) y <i>StringIndexer</i> para las categóricas. Para los árboles, "
            "<i>VectorAssembler</i> directamente sobre los índices (los árboles tratan las categóricas como tales "
            "gracias a los metadatos y se usa <i>maxBins = 64</i> para los 51 estados). Para la regresión logística, "
            "<i>OneHotEncoder</i>, <i>VectorAssembler</i> y <i>StandardScaler</i>. A la regresión logística se le "
            "quita <i>grade</i> (queda <i>sub_grade</i>, que la contiene) para que sus coeficientes sean "
            "interpretables. Los árboles usan todas las variables."),
          *vinetas([
              f"<b>Desbalanceo.</b> Solo un {pct(tasa_final, 1)} de los préstamos son impagos. Se añade una columna de "
              "pesos (<i>weightCol</i>) para que cada clase sume la mitad del peso total, calculada con la tasa del "
              "entrenamiento de cada experimento.",
              f"<b>Partición aleatoria 80/20 (experimentos A y B).</b> Con {n(pB['train'])} préstamos de entrenamiento "
              f"y {n(pB['test'])} de test, el error estándar del AUC en test es de unas {d(se_b, 4)} (fórmula de "
              f"Hanley y McNeil), es decir, un intervalo al 95 % de ±{d(1.96 * se_b, 3)}: suficiente para distinguir "
              "modelos que se diferencian en una centésima, sin quitar más datos al entrenamiento. El AUC calculado "
              "sobre un test es solo una estimación del AUC real del modelo, y su error depende de cuántos impagos y "
              "cuántos préstamos pagados contiene ese test. La fórmula de Hanley y McNeil calcula ese error a partir del "
              "propio AUC y de esos dos recuentos.",
              f"<b>Partición temporal (experimento C).</b> Entrenamiento con 2012-2015 ({n(pC['train'])} préstamos) y "
              f"test con todos los préstamos elegibles de 2016 ({n(pC['test'])}). Simula el uso real: entrenar con el "
              "pasado y predecir préstamos nuevos. Los hiperparámetros se eligen con <b>validación temporal</b>: cada "
              f"combinación se entrena con 2012-2014 ({n(pC.get('ajuste_train', 0))}) y se evalúa en 2015 "
              f"({n(pC.get('ajuste_val', 0))}). La mejor se reentrena con 2012-2015 y se evalúa una sola vez en 2016.",
              "<b>Ajuste de hiperparámetros en B.</b> <i>TrainValidationSplit</i> (80/20 dentro del entrenamiento) y "
              "reentrenamiento del mejor con todo el entrenamiento. No se usa <i>CrossValidator</i> porque con k "
              "pliegues multiplica por k el número de modelos: con más de un millón de filas, una sola validación ya "
              f"da un AUC estable (unos {n(round(0.2 * int(pB['train']), -3))} préstamos en la regresión logística y "
              f"el árbol, y unos {n(round(0.2 * FRAC_TUNING * int(pB['train']), -2))} en Random Forest y GBT, que se "
              f"ajustan con un {pct(100 * FRAC_TUNING, 0)} del entrenamiento), y el ajuste de Random Forest y GBT ya "
              f"ocupa {d(seg_tuning_arb / 60, 0)} minutos con una validación. Random Forest y GBT se ajustan además de "
              "uno en uno (<i>parallelism = 1</i>) por memoria.",
              "<b>Métricas.</b> El <b>AUC ROC</b> es la probabilidad de que el modelo dé más riesgo a un préstamo "
              "impagado que a uno pagado, elegidos al azar: 0,5 es azar y 1 ordenaría perfectamente. No depende del "
              f"umbral, pero con un {pct(tasa_final, 1)} de impagos puede parecer bueno aunque los préstamos marcados "
              "como riesgo sean en su mayoría buenos. Por eso se da protagonismo también al <b>AUC PR</b> (área bajo la "
              "curva precisión-recall), cuyo valor de azar es la tasa de impago y que mide directamente la precisión al "
              "detectar impagos. Además se dan recall, precisión y F1 de la clase impago con umbral 0,5. El AUC se "
              "calcula con la columna <i>probability</i>: en el árbol de decisión, <i>rawPrediction</i> contiene "
              "recuentos de clase y daría un AUC erróneo.",
          ]),
          tabla("t_rejillas", ["Modelo", "Rejilla de hiperparámetros", "Combinaciones", "Datos de ajuste"],
                filas_rejilla, [3.2, 8.0, 2.9, 2.6],
                "Hiperparámetros explorados (la misma rejilla en B y en la validación temporal de C)."),
          *subseccion("4.7 Decisiones de rendimiento"),
          *vinetas([
              "16 particiones de <i>shuffle</i> en lugar de las 200 por defecto: con 16 hilos, 200 particiones solo "
              "añaden tareas diminutas. En la práctica de la semana 9, bajar <i>spark.sql.shuffle.partitions</i> de 200 a 4 redujo el "
              "tiempo de más de 10 a unos 6 minutos.",
              "<i>persist</i> (memoria y disco) solo de los DataFrames que se reutilizan, con su <i>unpersist</i> al "
              "terminar: la tabla limpia durante el análisis, los conjuntos de entrenamiento y test de cada experimento "
              "y las predicciones de cada modelo, que se evalúan cuatro veces (AUC ROC, AUC PR, matriz de confusión y "
              "curva ROC).",
              "Conversión a Parquet una sola vez y lectura de solo las columnas necesarias.",
              "No usar <i>toPandas</i> sobre datos grandes: las curvas ROC, por ejemplo, se calculan en Spark agrupando "
              "las probabilidades en 1.000 tramos, y al <i>driver</i> solo llegan esos tramos.",
          ]),
          ]

    # 5. Resultados
    H += [*seccion("5. Análisis de resultados"),
          *subseccion("5.1 Limpieza y población"),
          P(f"De {n(filas_leidas)} filas leídas quedan {n(filas_finales)} préstamos con {n_features} variables y una "
            f"tasa de impago a {H_MESES} meses del {pct(tasa_final, 2)}. El paso que más filas elimina es "
            f"\"{paso_mayor['paso']}\", con {n(paso_mayor['descartadas'])} filas descartadas. "
            f"Motivo registrado: {paso_mayor['motivo']}. No es un "
            "problema de calidad sino de observación, porque esos préstamos aún no tienen un resultado a "
            f"{H_MESES} meses. El filtro de buró elimina los préstamos de 2007-2011 y parte de los de 2012, así que "
            f"<b>la población del modelo son los préstamos emitidos entre 2012 y {mes_anio(etq['fecha_max_emision'])}"
            "</b>, terminados o no."),
          figura("f_recuentos", figs["recuentos"], "Filas descartadas en cada paso de la limpieza (escala logarítmica).", 14),
          ]

    filas_cens = []
    for r in cens_todos:
        filas_cens.append([r["anio"], n(r["n_24m"]) if r.get("n_24m") not in ("", "0", None) else "no elegible",
                           pct(float(r["tasa_24m_pct"]), 2) if r.get("tasa_24m_pct") not in ("", None) else "-",
                           n(r["n_terminados"]), pct(float(r["tasa_terminados_pct"]), 2), pct(float(r["pct_terminado"]), 1)])
    pos_lp, pos_min = int(etq["positivos_regla_ultimo_pago"]), int(etq["positivos_regla_min"])
    H += [*subseccion(f"5.2 Etiqueta a {H_MESES} meses y sesgo de censura"),
          P(f"La {ref('t_censura')} y la {ref('f_censura')} muestran por qué se cambió la etiqueta. Si solo se usan los "
            "préstamos terminados, en los años recientes faltan los que siguen pagando con normalidad y sobran los que "
            "acabaron pronto, sobre todo por impago: la tasa entre terminados sube del "
            f"{pct(float(cens[0]['tasa_terminados_pct']), 1)} en {cens[0]['anio']} al "
            f"{pct(float(cens[-1]['tasa_terminados_pct']), 1)} en {cens[-1]['anio']}, cuando solo había terminado el "
            f"{pct(float(cens[-1]['pct_terminado']), 1)} de los préstamos. Con la etiqueta a {H_MESES} meses todos los "
            "años se miden con la misma ventana y la tasa se mueve entre el "
            f"{pct(min(float(r['tasa_24m_pct']) for r in cens), 1)} y el "
            f"{pct(max(float(r['tasa_24m_pct']) for r in cens), 1)}, un cambio que ya refleja la evolución real del "
            "riesgo y no la falta de observación."),
          tabla("t_censura", ["Año", f"Préstamos elegibles ({H_MESES} m)", f"Tasa a {H_MESES} meses",
                              "Préstamos terminados", "Tasa entre terminados", "% terminado al corte"],
                filas_cens, [1.4, 3.2, 2.6, 3.0, 3.0, 3.2],
                f"Etiqueta a {H_MESES} meses frente a la etiqueta \"solo terminados\" por año de emisión "
                "(préstamos limpios)."),
          figura("f_censura", figs["censura"], f"Izquierda: tasa de impago entre terminados y a {H_MESES} meses por "
                                               "año. Derecha: préstamos emitidos y terminados al corte (el porcentaje es "
                                               "la fracción terminada)."),
          P(f"<b>Limitación de la etiqueta.</b> El modelo predice \"impago en los dos primeros años\", no \"impago en "
            "algún momento\". En los préstamos de 2012-2013, que están completamente observados, solo el "
            f"{pct(etq['pct_impagos_antes_h_2012_2013'], 1)} de los impagos ocurre antes del mes {H_MESES}. En toda la "
            f"población hay {n(etq['impagos_tardios'])} impagos tardíos que quedan etiquetados como 0. A cambio, la "
            "etiqueta es comparable entre años y permite usar 2016 como test. Fechar el impago con el mínimo entre el "
            f"último pago y las cuotas pagadas añade {n(pos_min - pos_lp)} positivos "
            f"({pct(100 * (pos_min - pos_lp) / pos_min, 1)}) frente a usar solo el último pago."),
          ]

    H += [*subseccion("5.3 Análisis exploratorio"),
          P(f"La nota de Lending Club ordena bien el riesgo: la tasa de impago a {H_MESES} meses sube de forma monótona "
            f"desde el {pct(g['A'])} en la nota A hasta el {pct(g['G'])} en la G ({ref('f_eda')}, izquierda). Por eso "
            "es una referencia exigente."
            + (f" Por finalidad, los préstamos para <i>{pur_ok[0]['purpose']}</i> son los de más riesgo "
               f"({pct(float(pur_ok[0]['tasa_impago_pct']))}) y los de <i>{pur_ok[-1]['purpose']}</i> los de menos "
               f"({pct(float(pur_ok[-1]['tasa_impago_pct']))}). La mayoría son consolidación de deuda."
               if pur_ok else "")),
          figura("f_eda", figs["eda"], f"Tasa de impago a {H_MESES} meses por nota y por finalidad (la línea "
                                       "discontinua es la media)."),
          ]
    if figs["rechazados"]:
        H += [P(f"El análisis de los rechazados confirma que los concedidos son una población muy filtrada: hasta 2015 "
                f"la tasa de aprobación se mueve entre el {pct(min(hasta15))} y el {pct(max(hasta15))}, y cae al "
                f"{pct(float(ult['tasa_aprobacion_pct']))} en {ult['anio']}, cuando aumenta mucho el número de solicitudes "
                f"({ref('f_rechazados')}). Las rechazadas piden importes menores y tienen ratios de deuda más altos. El "
                "fichero de rechazados contiene además valores por defecto del formulario (picos de ratio de deuda en "
                "exactamente 0 % y 100 %, y de antigüedad laboral en \"&lt; 1 year\"), por lo que solo se usa para el "
                "análisis y no para los modelos."),
              figura("f_rechazados", figs["rechazados"], "Solicitudes aprobadas y rechazadas por año y tasa de aprobación.")]

    H += [*subseccion("5.4 Prueba de fuga"),
          P(f"Ninguna de las {n_features} variables supera el umbral: la más fuerte es <i>{top_fuga['variable']}</i> con "
            f"un AUC de {d(top_fuga['auc_simetrico'], 3)}, seguida de {lista_es(f'<i>{v}</i>' for v in seg_fuga)}. "
            "En cambio, las columnas eliminadas por fuga alcanzan un AUC mucho mayor "
            f"({ref('f_fuga')}, derecha), lo que confirma que la prueba funciona. La prueba tiene una "
            "limitación: no detecta todas las fugas. Columnas como <i>debt_settlement_flag</i> (acuerdo de pago de la "
            "deuda, que solo afecta a unos pocos préstamos) o <i>out_prncp</i> (capital pendiente en la fecha del "
            "dataset) solo se conocen después de conceder el préstamo, pero no superan el umbral porque separan mal los "
            "impagos en conjunto. Por eso la eliminación de columnas se decidió por el significado de cada una y la "
            "prueba de AUC se usa solo como comprobación adicional."),
          figura("f_fuga", figs["fuga"], "AUC de cada variable por sí sola y control con columnas eliminadas por fuga."),
          ]

    filas_a = []
    for m in MODELOS:
        for pesos, f in (("no", A_sin[m]), ("sí", A_con[m])):
            filas_a.append([NOMBRE_CORTO[m], pesos, d(f["auc_roc"], 3), d(f["auc_pr"], 3), d(f["accuracy"], 3),
                            d(f["recall_1"], 3), d(f["precision_1"], 3), d(f["f1_1"], 3)])
    txt_pesos = ""
    dt_sin = A_sin["DecisionTree"]
    dt_colapsado = abs(float(dt_sin["auc_roc"]) - 0.5) < 0.001
    if suben_pesos:
        solo_arboles = all(m in ("DecisionTree", "RandomForest") for m in suben_pesos)
        txt_pesos += (f" Con pesos el AUC sube en {lista_es(NOMBRE_CORTO[m] for m in suben_pesos)} ("
                      + ", ".join(signo(dif_pesos[m]) for m in suben_pesos) + ")"
                      + (": más hojas pasan a predecir impago y la poda de Spark, que se explica a continuación, "
                         "elimina menos cortes."
                         if solo_arboles else ": al dar más peso a los impagos, el modelo ordena mejor el riesgo."))
    if dt_colapsado:
        txt_pesos += (f" El caso más acusado es el árbol de decisión sin pesos, con un AUC de {d(dt_sin['auc_roc'], 3)} y un "
                      f"AUC PR de {d(dt_sin['auc_pr'], 3)}, igual a la tasa de impago del test. Sin pesos ninguna hoja "
                      "llega a un 50 % de impagos, así que todas predicen \"pagado\", y Spark, al terminar el "
                      "entrenamiento, poda los nodos cuyas dos hojas hijas predicen la misma clase (comportamiento por "
                      "defecto desde la versión 2.4, SPARK-3159, que no se puede desactivar desde PySpark). La poda se "
                      "repite hacia arriba, el árbol queda reducido a un solo nodo y asigna la misma probabilidad a todos "
                      "los préstamos. Con pesos, las hojas de riesgo alto pasan a predecir impago y el árbol conserva sus "
                      "cortes, aunque con los parámetros por defecto (profundidad 5) su curva ROC tiene pocos puntos.")
    if bajan_pesos:
        txt_pesos += (f" En cambio, en {lista_es(NOMBRE_CORTO[m] for m in bajan_pesos)} el AUC baja ("
                      + ", ".join(signo(dif_pesos[m]) for m in bajan_pesos) + "): los pesos mejoran el recall con "
                      "umbral 0,5 pero no siempre la capacidad de ordenar el riesgo.")
    if iguales_pesos:
        txt_pesos += (f" En {lista_es(NOMBRE_CORTO[m] for m in iguales_pesos)} el AUC apenas cambia: ahí los pesos "
                      "desplazan el punto de corte, no la capacidad de ordenar el riesgo.")
    H += [*subseccion("5.5 Efecto de los pesos de clase (experimento A)"),
          P(f"Sin pesos, los modelos aprenden a predecir casi siempre \"pagado\": la accuracy "
            + (f"ronda el {pct(100 * min(acc_sin), 0)}" if round(100 * min(acc_sin)) == round(100 * max(acc_sin))
               else f"está entre el {pct(100 * min(acc_sin), 0)} y el {pct(100 * max(acc_sin), 0)}")
            + f" (un modelo que siempre dijera \"pagado\" "
            f"acertaría el {pct(100 - tasa_test_b, 0)}), pero el recall del impago es casi nulo. "
            + (f"El más bajo es el de {rec_sin_min_txt}" if len(rec_sin_mins) == 1 else f"Los más bajos son los de {rec_sin_min_txt}")
            + f" ({d(A_sin[rec_sin_min]['recall_1'], 2)}). Con pesos, el recall sube a "
            f"{d(min(rec_con), 2)}-{d(max(rec_con), 2)} a cambio de más falsos positivos." + txt_pesos +
            " Es un buen ejemplo de por qué la accuracy no basta con clases desbalanceadas."),
          tabla("t_a", ["Modelo", "Pesos", "AUC", "AUC PR", "Accuracy", "Recall impago", "Precisión impago", "F1 impago"],
                filas_a, [3.4, 1.4, 1.4, 1.6, 1.9, 2.2, 2.5, 2.0],
                f"Experimento A: parámetros por defecto, partición aleatoria ({n(pB['train'])} filas de "
                f"entrenamiento y {n(pB['test'])} de test)."),
          figura("f_pesos", figs["pesos"], "Recall del impago y AUC sin y con pesos de clase (el eje del AUC empieza en "
                                           "0,5, el valor de un clasificador aleatorio)."),
          ]

    filas_b = [["Referencia (sub_grade)", "-", d(ref_a, 3), d(ref_a_pr, 3), "-", "-", "-"]]
    for m in MODELOS:
        f = B[m]
        filas_b.append([NOMBRE_CORTO[m], params_es(json.loads(f["parametros"] or "{}")), d(f["auc_roc"], 3),
                        d(f["auc_pr"], 3), d(f["recall_1"], 3), d(f["precision_1"], 3), d(f["f1_1"], 3)])
    mejor_ajuste = max(MODELOS, key=lambda m: ganancia_tuning[m])
    H += [*subseccion("5.6 Modelos ajustados (experimento B)"),
          P(f"El mejor modelo es <b>{NOMBRE_CORTO[mejor_b]}</b>, con un AUC de {d(fb['auc_roc'], 3)} frente a "
            f"{d(ref_a, 3)} de la nota de Lending Club ({signo(auc(fb) - ref_a)}), una diferencia "
            f"{'claramente mayor que el' if auc(fb) - ref_a > 3 * 1.96 * se_b else 'del orden del'} error del AUC en test "
            f"(±{d(1.96 * se_b, 3)}). Su AUC PR es {d(fb['auc_pr'], 3)}, {d(lift_pr, 1)} veces la tasa de impago del test "
            f"({pct(tasa_test_b, 1)}), que es lo que conseguiría el azar, y frente a {d(ref_a_pr, 3)} de la referencia. "
            f"Con umbral 0,5 detecta el {pct(100 * float(fb['recall_1']), 0)} de los impagos ({n(tp)} de "
            f"{n(tp + fn_)}) con una precisión del {pct(100 * float(fb['precision_1']), 0)}: por cada impago detectado "
            f"hay unos {d(fp / max(tp, 1), 1)} préstamos buenos marcados como riesgo. "
            + (f"La regresión logística queda muy cerca ({d(B['LogisticRegression']['auc_roc'], 3)}), lo que indica que "
               "la relación entre las variables y el impago es en gran parte aditiva."
               if mejor_b != "LogisticRegression" and dif_lr < 0.01 else
               (f"La regresión logística queda a {d(dif_lr, 3)} ({d(B['LogisticRegression']['auc_roc'], 3)})."
                if mejor_b != "LogisticRegression" else ""))),
          tabla("t_b", ["Modelo", "Mejores hiperparámetros", "AUC", "AUC PR", "Recall", "Precisión", "F1"],
                filas_b, [3.4, 4.8, 1.5, 1.6, 1.6, 1.9, 1.6],
                "Experimento B: modelos ajustados y con pesos, partición aleatoria."),
          figura("f_roc", figs["roc"], "Curvas ROC de los modelos ajustados.", 10.5),
          P("Frente a los parámetros por defecto con pesos (experimento A), el ajuste cambia el AUC en "
            + ", ".join(f"{signo(ganancia_tuning[m])} ({NOMBRE_CORTO[m]})" for m in MODELOS)
            + f". La mayor mejora es la de {NOMBRE_CORTO[mejor_ajuste]}."
            + (f" La regresión logística elige regParam = {valor_es(lr_reg)}." if lr_reg is not None else "")
            + (f" Algunos valores elegidos quedan en el borde de la rejilla: {lista_es(bordes_b)}. El óptimo podría "
               "estar fuera de lo probado. Sin embargo, en las ejecuciones previas, con la etiqueta anterior, ampliar la "
               "rejilla apenas cambió el AUC de validación." if bordes_b else " Ningún valor elegido queda en el borde de la rejilla.")),
          P("Las rejillas se fijaron solo con el AUC de validación de ejecuciones anteriores, nunca con el de test. "
            "Esas ejecuciones usaban todavía la etiqueta anterior (solo préstamos terminados), así que sus cifras no "
            "son comparables con las de este informe. En la primera, con rejillas más pequeñas, casi todos los modelos eligieron un valor en el borde. En la "
            "segunda se ampliaron todas: el árbol con profundidad 12 y 20 empató en validación (0,7054) y la regresión "
            "logística con regParam 0 y 0,001 también (0,7219 frente a 0,7218). Ampliar la rejilla solo mejoró al GBT, "
            "en unas 0,002 de AUC de validación. Esa misma ejecución falló por falta de memoria "
            "(<i>OutOfMemoryError: Java heap space</i>) al ajustar el Random Forest, porque "
            "<i>TrainValidationSplit</i> entrenaba en paralelo dos bosques, uno de ellos de 200 árboles con "
            "profundidad 14, y no cabían en los 10 GB del <i>driver</i>. La rejilla final mantiene los valores "
            "empatados, regulariza la regresión logística con valores pequeños, limita el Random Forest a 150 árboles y "
            "explora árboles más someros en el GBT. Random Forest y GBT se ajustan de uno en uno."),
          *([P(txt_tuning_actual())] if txt_tuning_actual() else []),
          ]

    filas_val = []
    for m in MODELOS:
        mv = mejor_val("C", m)
        filas_val.append([NOMBRE_CORTO[m], str(n_comb("C", m)), params_es(mejores_c.get(m, {})),
                          d(mv["auc_validacion"], 3) if mv else "-", params_es(mejores_b.get(m, {})),
                          d(Cm[m]["auc_roc"], 3)])
    filas_c = [["Referencia (sub_grade)", d(ref_a, 3), d(ref_c, 3), d(ref_c - ref_a, 3), d(ref_a_pr, 3), d(ref_c_pr, 3)]]
    for m in MODELOS:
        filas_c.append([NOMBRE_CORTO[m], d(B[m]["auc_roc"], 3), d(Cm[m]["auc_roc"], 3), d(-caidas[m], 3),
                        d(B[m]["auc_pr"], 3), d(Cm[m]["auc_pr"], 3)])
    rec_c = [float(Cm[m]["recall_1"]) for m in MODELOS]
    rec_b = [float(B[m]["recall_1"]) for m in MODELOS]
    t_tr, t_te = 100 * float(pC["tasa_train"]), 100 * float(pC["tasa_test"])
    cp = {int(r["issue_year"]): r for r in cambios_prod}
    a_te = max(cp) if cp else None
    if a_te and (a_te - 1) in cp:
        c0, c1 = cp[a_te - 1], cp[a_te]
        f0 = lambda k, r: float(r[k])
        txt_prod = ("Segundo, " + str(a_te) + " trae cambios de producto que el entrenamiento apenas ha visto "
                    f"(<i>cambios_producto.csv</i>): las solicitudes conjuntas pasan del "
                    f"{pct(f0('pct_joint_app', c0), 2)} de los préstamos en {a_te - 1} al {pct(f0('pct_joint_app', c1), 2)} "
                    f"en {a_te}, los préstamos de más de 35.000 dólares "
                    + (f"solo aparecen en {a_te} ({pct(f0('pct_mas_35000', c1), 1)})" if f0("pct_mas_35000", c0) == 0
                       else f"pasan del {pct(f0('pct_mas_35000', c0), 1)} al {pct(f0('pct_mas_35000', c1), 1)}")
                    + " y el listado inicial completo (<i>initial_list_status</i> = w) pasa del "
                    f"{pct(f0('pct_initial_list_w', c0), 1)} al {pct(f0('pct_initial_list_w', c1), 1)}.")
    else:
        txt_prod = ("Segundo, 2016 trae cambios de producto que el entrenamiento apenas ha visto: más solicitudes "
                    "conjuntas, préstamos de más de 35.000 dólares y más préstamos en el listado inicial completo "
                    "(<i>initial_list_status</i> = w).")
    rb, rc = float(B[mejor_c]["recall_1"]), float(Cm[mejor_c]["recall_1"])
    pb_, pc_ = float(B[mejor_c]["precision_1"]), float(Cm[mejor_c]["precision_1"])
    txt_umbral = (f"Con umbral 0,5, el recall de {NOMBRE_CORTO[mejor_c]} "
                  + ("baja ligeramente" if rc < rb else ("sube ligeramente" if rc > rb else "no cambia"))
                  + f" respecto a B (de {d(rb, 2)} a {d(rc, 2)}) y su precisión "
                  + ("sube" if pc_ > pb_ else ("baja" if pc_ < pb_ else "no cambia"))
                  + f" (de {d(pb_, 2)} a {d(pc_, 2)})"
                  + (", coherente con una tasa base mayor" if pc_ > pb_ and t_te > t_tr else "")
                  + ". El AUC no depende del umbral.")
    if len(superan_c) == len(MODELOS):
        txt_sup = "Todos los modelos siguen superando a la nota de Lending Club con préstamos de un año que no han visto."
    elif superan_c:
        txt_sup = (f"Superan a la nota de Lending Club {lista_es(NOMBRE_CORTO[m] for m in superan_c)}. El resto queda "
                   "por debajo con préstamos de un año que no han visto.")
    else:
        txt_sup = "Ningún modelo supera a la nota de Lending Club en 2016."
    H += [*subseccion("5.7 Robustez temporal (experimento C)"),
          P(f"La {ref('t_val_c')} resume la selección de hiperparámetros con validación temporal (entrenamiento "
            "2012-2014, validación 2015). "
            + (f"La validación temporal elige valores distintos de los del experimento B en "
               f"{lista_es(NOMBRE_CORTO[m] for m in distintos_c)}"
               if distintos_c else "La validación temporal elige los mismos valores que el experimento B")
            + (f". Quedan en el borde de la rejilla {lista_es(bordes_c)}." if bordes_c else ".")
            + " Al no usar préstamos de 2016 en ninguna decisión, el AUC en 2016 es una estimación honesta del "
              "rendimiento en préstamos futuros."),
          tabla("t_val_c", ["Modelo", "Comb.", "Elegidos en C (validación 2015)", "AUC validación 2015",
                            "Elegidos en B", "AUC test 2016"],
                filas_val, [3.0, 1.4, 4.0, 2.1, 4.0, 2.0],
                "Validación temporal del experimento C y comparación con los hiperparámetros de B.", fuente=8),
          tabla("t_c", ["Modelo", "AUC B", "AUC C (2016)", "Diferencia", "AUC PR B", "AUC PR C"], filas_c,
                [4.4, 2.2, 2.6, 2.4, 2.3, 2.3], "Comparación entre la partición aleatoria (B) y la temporal (C)."),
          P(f"Como recoge la {ref('t_c')}, entrenando con 2012-2015 ({n(pC['train'])} préstamos, {pct(t_tr, 1)} de impago) y evaluando con 2016 "
            f"({n(pC['test'])}, {pct(t_te, 1)}), el AUC {txt_cambio_auc()} respecto al experimento B según el modelo, y {signo(ref_c - ref_a)} en la "
            f"referencia. Como la nota de Lending Club también cambia, la comparación justa es la ventaja sobre ella: "
            f"el mejor modelo supera a la referencia en {signo(auc(fb) - ref_a)} en B y en "
            f"{signo(auc(Cm[mejor_c]) - ref_c)} en C"
            + (", así que en 2016 los préstamos son algo más fáciles de ordenar para todos (también para la nota), "
               "pero la ventaja del modelo se reduce un poco al predecir un año que no ha visto. "
               if (ref_c > ref_a and (auc(Cm[mejor_c]) - ref_c) < (auc(fb) - ref_a)) else ". ")
            + f"El más estable es {NOMBRE_CORTO[mas_estable]}"
            + (f" y el que más cae {NOMBRE_CORTO[mas_fragil]}. " if caidas[mas_fragil] > 0 else ". ") +
            f"El mejor en 2016 es {NOMBRE_CORTO[mejor_c]} con {d(Cm[mejor_c]['auc_roc'], 3)} "
            f"({signo(auc(Cm[mejor_c]) - ref_c)} sobre la referencia) y un AUC PR de {d(pr_c[mejor_c], 3)}. {txt_sup}"),
          figura("f_comparativa", figs["comparativa"], "AUC de la referencia y de los modelos ajustados en las dos "
                                                       "particiones (el eje empieza en 0,5, el valor del azar)."),
          P("Hay que tener en cuenta tres matices. Primero, los dos tests no son la misma población, así que la "
            "diferencia mezcla el efecto del tiempo con el de la muestra. " + txt_prod + " Tercero, la tasa de "
            f"impago del test ({pct(t_te, 1)}) es "
            + ("mayor" if t_te > t_tr else "menor") + f" que la del entrenamiento ({pct(t_tr, 1)}). " + txt_umbral),
          ]

    desc_top = [f"{GLOSARIO[r['variable']]} (<i>{r['variable']}</i>)" if r["variable"] in GLOSARIO
                else f"<i>{r['variable']}</i>" for r in top_gbt]
    H += [*subseccion("5.8 Importancia de variables"),
          P(f"Las cinco variables más importantes del GBT son {lista_es(desc_top)}, que juntas suman el "
            f"{pct(peso_top, 0)} de la importancia total ({ref('f_importancia')}). La importancia por impureza hay que "
            "leerla con cautela: favorece a las categóricas con muchos valores"
            + (f", y <i>addr_state</i> aparece en el puesto {pos_state} del GBT aunque por sí sola solo consigue un AUC "
               f"de {d(auc_state, 3)} (puesto {rank_state} de {len(auc_var)} en la prueba de fuga)" if pos_state else "")
            + ". La forma rigurosa de comprobarlo sería la importancia por permutación. En la regresión logística "
            + ("(sin <i>grade</i>) " if not lr_tiene_grade else "")
            + f"los coeficientes estandarizados mayores son los de {lista_es(f'<i>{v}</i>' for v in lr_top)}. "
            + (f"La regularización L2 es débil: con regParam = {valor_es(lr_reg)} el AUC ({d(B['LogisticRegression']['auc_roc'], 4)}) "
               f"es prácticamente el de la regresión sin regularizar del experimento A "
               f"({d(A_sin['LogisticRegression']['auc_roc'], 4)}), así que no garantiza coeficientes estables. "
               if lr_reg is not None else "")
            + "Por eso los coeficientes se leen solo en signo y orden aproximado: la cuota y el importe están muy "
            "correlacionados, igual que el tipo de interés y la subnota, y el modelo reparte el efecto entre ellos"
            + (f", hasta el punto de que <i>installment</i> sale con {signo(coef_lr['installment'], 2)} y "
               f"<i>loan_amnt</i> con {signo(coef_lr['loan_amnt'], 2)}."
               if {"installment", "loan_amnt"} <= set(coef_lr) and coef_lr["installment"] * coef_lr["loan_amnt"] < 0
               else ", de modo que alguno puede salir con el signo contrario al esperado.")),
          figura("f_importancia", figs["importancia"], "Variables más importantes del GBT y mayores coeficientes de la "
                                                       "regresión logística.", 14),
          ]

    H += [*subseccion("5.9 Tiempos de ejecución"),
          tabla("t_tiempos", ["Fase", "Segundos", "Minutos"],
                [[k, n(v), d(v / 60, 1)] for k, v in seg_fase.items()],
                [8.0, 3.0, 3.0], "Tiempo de cada fase del notebook con los datos completos y 16 hilos."),
          P(f"El notebook completo tarda {d(seg_total / 60, 0)} minutos. La lectura, el perfil y la limpieza de 1,7 GB "
            "se hacen en pocos minutos. Casi todo el tiempo se va en los modelos y, dentro de ellos, en el ajuste de "
            "hiperparámetros de Random Forest y GBT, que entrenan decenas de modelos sobre cientos de miles de filas."),
          ]

    H += seccion_escalabilidad()

    # 6. Conclusiones
    H += [*seccion("6. Conclusiones"),
          *vinetas([
              f"<b>Limpieza y definición de la etiqueta.</b> La fiabilidad de los resultados depende sobre todo de esta fase. El dataset trae filas basura, un "
              f"{pct(pct_no_term, 0)} de préstamos sin terminar, {n_fuga} columnas con fuga, bloques de columnas que "
              "solo existen desde 2015 y anomalías que resultan ser solicitudes conjuntas. Usar solo los préstamos "
              f"terminados sesgaba la etiqueta (la tasa media entre terminados era del {pct(tasa_term_media, 1)}). La "
              f"etiqueta a {H_MESES} meses mide todos los años con la misma ventana. Cada decisión se ha medido con el "
              "perfil, se ha registrado en la tabla de recuentos y se ha comprobado con <i>assert</i>.",
              f"<b>Mejora sobre la nota de Lending Club.</b> El mejor modelo ({NOMBRE_CORTO[mejor_b]}) "
              f"llega a un AUC de {d(fb['auc_roc'], 3)} frente a {d(ref_a, 3)}, y a un AUC PR de {d(fb['auc_pr'], 3)} "
              f"frente a {d(ref_a_pr, 3)}. La mejora es pequeña porque la nota ya resume la mayor parte de la información "
              "de riesgo de la solicitud, y porque los préstamos analizados ya pasaron el filtro de aprobación de "
              "Lending Club. Con los datos de la solicitud, el impago solo se puede predecir en parte.",
              f"<b>Evaluación con clases desbalanceadas.</b> Sin pesos los modelos aciertan en torno al "
              f"{pct(100 * sum(acc_sin) / len(acc_sin), 0)} sin apenas detectar impagos. Con pesos detectan entre el "
              f"{pct(100 * min(rec_con), 0)} y el {pct(100 * max(rec_con), 0)}. Por eso la comparación se basa en el AUC ROC, "
              "el AUC PR y el recall de la clase impago, y no en la accuracy. En un caso real, el umbral se elegiría "
              "según el coste de un impago frente al de rechazar a un buen cliente.",
              "<b>Robustez temporal.</b> Con hiperparámetros elegidos por validación temporal y test en 2016, el AUC "
              f"{txt_cambio_auc()} respecto a la partición aleatoria ({signo(ref_c - ref_a)} en la nota de Lending Club). "
              f"La ventaja del mejor modelo sobre la nota pasa de {signo(auc(fb) - ref_a)} a {signo(auc(Cm[mejor_c]) - ref_c)}"
              + (" y todos los modelos siguen por encima de la referencia, así que el modelo mantiene su utilidad al "
                 "predecir un año que no ha visto." if len(superan_c) == len(MODELOS) else
                 (f" y siguen por encima de la referencia {lista_es(NOMBRE_CORTO[m] for m in superan_c)}." if superan_c
                  else ", y ningún modelo supera a la referencia en 2016.")),
              "<b>Regresión logística frente a los ensembles.</b> La regresión logística queda a "
              f"{d(dif_lr, 3)} del mejor modelo. Como es más rápida de entrenar y más fácil de explicar, es una "
              "alternativa razonable en riesgo de crédito, donde las decisiones suelen tener que justificarse." if mejor_b != "LogisticRegression" else
              "<b>Regresión logística como mejor modelo.</b> La regresión logística supera a los ensembles. Además es "
              "más rápida de entrenar y más fácil de explicar, algo relevante en riesgo de crédito, donde las decisiones "
              "suelen tener que justificarse.",
              "<b>Procesamiento con Spark en un portátil.</b> Leer en paralelo el CSV descomprimido, convertir a "
              "Parquet una sola vez, cachear solo lo que se reutiliza, ajustar las particiones de <i>shuffle</i> a los "
              "núcleos y traer al <i>driver</i> solo agregados permite procesar casi 30 millones de filas y entrenar "
              "decenas de modelos con la misma API que se usaría en un clúster." + resumen_escalabilidad_conclusiones(),
          ]),
          *subseccion("Limitaciones y trabajo futuro"),
          *vinetas([
              "<b>Sesgo de selección.</b> El modelo solo ha visto préstamos concedidos. Para aplicarlo a todos los "
              "solicitantes harían falta técnicas de <i>reject inference</i>, que asignan una etiqueta estimada a los "
              "rechazados.",
              f"<b>Horizonte de {H_MESES} meses.</b> Los impagos tardíos quedan como 0 (en 2012-2013 solo el "
              f"{pct(etq['pct_impagos_antes_h_2012_2013'], 1)} de los impagos ocurre antes del mes {H_MESES}). Un "
              "análisis de supervivencia aprovecharía toda la historia de cada préstamo, también la de los que seguían "
              "en curso, y daría la probabilidad de impago a cualquier plazo.",
              "<b>Interpretabilidad.</b> Calcular la importancia por permutación y eliminar variables redundantes "
              "(cuota e importe, tipo de interés y subnota) daría una lectura más fiable de qué factores explican el impago.",
              "<b>Búsqueda de hiperparámetros limitada por la memoria del portátil.</b> En modo local todo se ejecuta "
              "en la JVM del <i>driver</i>: entrenar en paralelo modelos grandes (200 árboles profundos) agotó los 10 GB "
              "disponibles. Una búsqueda más amplia, con validación cruzada, requeriría un clúster con varios "
              "ejecutores. También queda pendiente ajustar el umbral de decisión según una matriz de costes.",
          ]),
          ]

    # 7. IA
    H += [*seccion("7. Uso de herramientas de IA"),
          P(f"Para este trabajo se ha usado Claude (Anthropic) en modo agente como asistente para las siguientes tareas: comparación de datasets "
            "candidatos, planteamiento de las fases, análisis del dataset y propuesta de las reglas de limpieza, "
            "validación de la etiqueta a 24 meses, revisión y mejora del código de los scripts, generación del notebook en base a los scripts, revisión de los "
            "resultados y creación del borrador del informe. Todas las cifras proceden de la ejecución real del código en el "
            "portátil, y cada decisión ha sido revisada por el alumno y contrastado con los datos (perfil, recuentos, comprobaciones con "
            "<i>assert</i> y la prueba de fuga)."),
          P("Como técnicas de uso de la IAGen se han usado principalmente dos, context engineering y agent harness. Estas ayudan a que el asistente "
            "tenga el contexto adecuado en todo momento y restringe el acceso y las acciones disponibles. En lugar de utilizar prompts definidos en sesiones sueltas, " 
            "se ha utilizado una unica sesión en la que se mantenía y cuidaba el contexto que el agente recibía sobre el estado del proyecto. " 
            "Es por eso que no se posible proporcionar un lisado de prompts. Con el objetivo de aportar claridad de como se ha utilizado la IAGen y los resultados obtenidos, " \
            "se ha realizado un informe en base a la sesión utilizada en la que la propia IA analiza cuál ha sido su papel, que ha fallos ha identificado por si misma o " 
            "que fallos identificó el alumno y que errores ha prevenido. Este informe se encuentra en el archivo informe_ia.md dentro del repositorio"),
          P("Como conclusiones personales del uso de la se establecen las siguientes:"),
          *vinetas(["<b>Uso con conocimiento.</b> Si se usa la IAGen con conocimiento de las técnicas disponibles, es capaz de multiplicar la productividad y permite desarrollar "
                    "proyectos que antes costaban semanas o meses en varios días. Las habilidades para su uso determinan su rendimiento y resultado final.",
                    "<b>Verificar con los datos antes de escribir reglas.</b> Las suposiciones de la IA sobre formatos (int_rate, emp_length) y "
                    "sobre el resultado de su propia propuesta (el número de filas de la etiqueta a 24 meses) fueron desmentidas por los datos. " 
                    "El perfilado con DuckDB y la coincidencia exacta entre DuckDB y Spark (1.215.056 filas, 12,77 %) fueron las comprobaciones más fiables. ",
                    "<b>Usar revisores independientes.</b> Los revisores de solo lectura encontraron problemas que el autor no vio: la censura dentro de A y B, el uso "
                    "del test para decidir rejillas, los coeficientes no identificables y frases que contradecían los resultados. Un revisor es más útil si recalcula "
                    "las cifras a partir de los datos brutos y no se limita a leer las conclusiones.",
                    "<b>Compartir una especificación.</b> La especificación común y el contrato de ficheros permitieron que varios subagentes trabajaran sobre las "
                    "mismas definiciones en la versión 2.",
                    "<b>Validar con muestras antes de las ejecuciones largas.</b> Esto detectó errores antes de gastar minutos de ejecución. Aun así, un fallo de memoria "
                    "(OutOfMemoryError) solo apareció en la ejecución real, y el propio registro admite que los scripts de la versión 2 solo se probaron con muestra "
                    "antes de la ejecución final.",
                    "<b>Cuidar los ficheros compartidos.</b> La pérdida de una corrección por una edición simultánea llevó a hacer copias de seguridad y comprobaciones de md5.",
                    "<b>Los textos también necesitan verificación.</b> Una parte importante de los errores fueron frases, no cálculos: conclusiones sin respaldo, cifras copiadas"
                    " a mano y explicaciones no comprobadas. Conviene que las cifras del texto salgan de los ficheros de resultados.",
                    "<b>El alumno como responsable de las decisiones.</b> La IA tiene un alto grado de capacidad y conocimiento, pero el criterio y la capacidad de decsión "
                    "sigue recayendo en el alumno. Entre otras muchas decisiones, en este proyecto se eligió el dataset, rechazó una partición demasiado pequeña, "
                    "exigió revisores y pidió corregir la censura. La IA sirve como asistente de generación de código pero es deber del alumno identificar los fallos, "
                    "opciones de mejoras y debilidades del proyecto."])]
          

    # Referencias
    H += [*subseccion("Referencias"),
          *vinetas([
              "Lending Club Loan Data (Kaggle): kaggle.com/datasets/wordsforthewise/lending-club",
              "Lending Club, diccionario de datos (LCDataDictionary.xlsx), incluido con el dataset.",
              "Documentación de Apache Spark 4.2: Spark SQL y DataFrames, MLlib y ajuste de modelos "
              "(<i>ML Tuning: model selection and hyperparameter tuning</i>), spark.apache.org/docs.",
              "Basel Committee on Banking Supervision (2006). <i>International Convergence of Capital Measurement and "
              "Capital Standards (Basilea II)</i>. Bank for International Settlements. Define la probabilidad de impago "
              "a horizonte fijo de un año.",
              "Hand, D. J. y Henley, W. E. (1997). Statistical classification methods in consumer credit scoring: a "
              "review. <i>Journal of the Royal Statistical Society, Series A</i>, 160(3), 523-541 (incluye el problema "
              "de <i>reject inference</i>).",
              "Siddiqi, N. (2017). <i>Intelligent Credit Scoring</i>, 2.ª ed. Wiley (definición de la ventana de "
              "desempeño y <i>reject inference</i>).",
              "Hanley, J. A. y McNeil, B. J. (1982). The meaning and use of the area under a receiver operating "
              "characteristic (ROC) curve. <i>Radiology</i>, 143(1), 29-36.",
              "Fawcett, T. (2006). An introduction to ROC analysis. <i>Pattern Recognition Letters</i>, 27(8), 861-874.",
              "Saito, T. y Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when "
              "evaluating binary classifiers on imbalanced datasets. <i>PLoS ONE</i>, 10(3), e0118432.",
          ])]
    return H


H = construir()          # primera pasada: asigna los números de figuras y tablas
REFS = dict(nuevos_refs)
H = construir()          # segunda pasada: las referencias ya tienen su número
assert dict(nuevos_refs) == REFS, "la numeración de figuras y tablas no es estable"

doc = SimpleDocTemplate(SALIDA, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                        title="Predicción del impago en préstamos de Lending Club con Apache Spark", author=AUTOR)
doc.build(H, onLaterPages=pie_pagina)
print(f"Informe generado: {SALIDA} ({contador['tabla']} tablas, {contador['figura']} figuras)")
