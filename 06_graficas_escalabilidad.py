"""
06_graficas_escalabilidad.py
Tablas, métricas y figuras del experimento de escalabilidad a partir de los tiempos crudos que
guarda 05_escalabilidad.py en resultados/escalabilidad.json (lo llama él mismo al terminar).

Para cada experimento y formato (sin las ejecuciones de calentamiento):
  - tiempo medio, desviación típica poblacional (como en la semana 8) y mínimo por número de cores
  - speedup S(p) = T(1)/T(p) y eficiencia E(p) = S(p)/p (si no se midió p = 1, se toma como base el
    menor p medido: S relativo y E(p) = S(p)·p0/p)
  - fracción serie de Amdahl f, ajustada por mínimos cuadrados con todos los p: de
    S(p) = 1/(f + (1-f)/p) se obtiene 1/S - 1/p = f·(1 - 1/p), una recta por el origen, así que
    f = Σ x·y / Σ x², con x = 1 - 1/p e y = 1/S - 1/p. También se da la f despejada solo con el
    mayor p (el cálculo de la semana 8) y el speedup máximo teórico 1/f.
  - comparación de formatos (E2) con el máximo de cores y amortización de la conversión a Parquet
  - escalado con el volumen (E4): ajuste lineal T = a + b·v (a = coste fijo, b = coste por volumen)

Salidas (en resultados/, o en la carpeta de --resultados):
  escalabilidad_tabla.csv, escalabilidad_resumen.json, escalabilidad_speedup.png,
  escalabilidad_formatos.png y escalabilidad_volumen.png (si hay datos de E4).

Uso:  python 06_graficas_escalabilidad.py [--resultados resultados_muestra]
"""
import argparse
import csv
import json
import os
import statistics
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

BASE = os.path.dirname(os.path.abspath(__file__))
AZUL, NARANJA, VERDE, AMARILLO, VIOLETA, GRIS, ROJO = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                       "#6a4ce2", "#9c9c9c", "#d63031")
DESCRIPCION = {
    ("E1", "csv"): "E1 limpieza CSV -> Parquet",
    ("E2", "csv"): "E2 consulta CSV",
    ("E2", "csv_gz"): "E2 consulta CSV .gz",
    ("E2", "parquet_crudo"): "E2 consulta Parquet crudo",
    ("E2", "parquet_limpio"): "E2 consulta Parquet limpio",
    ("E2", "csv_rechazados"): "E2 consulta rechazados (CSV)",
    ("E3", "LR"): "E3 regresión logística",
    ("E3", "GBT"): "E3 GBT",
    ("E4", "parquet_crudo"): "E4 consulta Parquet crudo",
}
COLOR = {("E1", "csv"): VIOLETA, ("E2", "csv"): AZUL, ("E2", "csv_gz"): ROJO, ("E2", "parquet_crudo"): VERDE,
         ("E2", "parquet_limpio"): AMARILLO, ("E2", "csv_rechazados"): NARANJA, ("E3", "LR"): AZUL,
         ("E3", "GBT"): NARANJA}
NOMBRE_FORMATO = {"csv": "CSV", "csv_gz": "CSV .gz", "parquet_crudo": "Parquet crudo",
                  "parquet_limpio": "Parquet limpio", "csv_rechazados": "Rechazados (CSV)"}


def d(x, dec=2):
    return f"{x:.{dec}f}".replace(".", ",")


def fmt_eje(ax, dec=0, eje="y"):
    f = mticker.FuncFormatter(lambda v, _: f"{v:.{dec}f}".replace(".", ","))
    (ax.yaxis if eje == "y" else ax.xaxis).set_major_formatter(f)


def amdahl(cores, speedup):
    """f por mínimos cuadrados (todos los p > 1) y f despejada con el mayor p. Solo si la base es p = 1."""
    pares = [(1 - 1 / p, 1 / s - 1 / p) for p, s in zip(cores, speedup) if p > 1 and s > 0]
    if cores[0] != 1 or not pares:
        return None, None
    f_mc = sum(x * y for x, y in pares) / sum(x * x for x, _ in pares)
    p, s = cores[-1], speedup[-1]
    f_pmax = (1 / s - 1 / p) / (1 - 1 / p)
    acotar = lambda v: min(1.0, max(0.0, v))
    return acotar(f_mc), acotar(f_pmax)


def series(mediciones):
    """Agrupa por (experimento, formato, volumen) -> cores -> lista de mediciones válidas."""
    grupos = {}
    for m in mediciones:
        if "error" in m or m.get("calentamiento"):
            continue
        g = grupos.setdefault((m["experimento"], m["formato"], float(m.get("volumen", 1))), {})
        g.setdefault(int(m["cores"]), []).append(m)
    return grupos


def resumir(clave, por_cores):
    exp, formato, vol = clave
    cores = sorted(por_cores)
    t = {c: [m["segundos"] for m in por_cores[c]] for c in cores}
    medio = [statistics.mean(t[c]) for c in cores]
    desv = [statistics.pstdev(t[c]) if len(t[c]) > 1 else 0.0 for c in cores]
    p0 = cores[0]
    speedup = [medio[0] / x for x in medio]
    eficiencia = [s * p0 / c for s, c in zip(speedup, cores)]
    f_mc, f_pmax = amdahl(cores, speedup)
    i_mejor = max(range(len(cores)), key=lambda i: speedup[i])
    ultima = por_cores[cores[-1]][-1]
    return {
        "experimento": exp, "formato": formato, "volumen": vol,
        "descripcion": DESCRIPCION.get((exp, formato), f"{exp} {formato}"),
        "cores": cores, "n": [len(t[c]) for c in cores],
        "tiempos": [[round(x, 2) for x in t[c]] for c in cores],
        "t_medio": [round(x, 3) for x in medio], "t_desv": [round(x, 3) for x in desv],
        "t_min": [round(min(t[c]), 3) for c in cores],
        "t_proceso_medio": [round(statistics.mean(m["segundos_proceso"] for m in por_cores[c]), 3) for c in cores],
        "speedup": [round(x, 3) for x in speedup], "eficiencia": [round(x, 3) for x in eficiencia],
        "base_cores": p0,
        "f_amdahl": None if f_mc is None else round(f_mc, 4),
        "f_amdahl_pmax": None if f_pmax is None else round(f_pmax, 4),
        "s_max_amdahl": None if not f_mc else round(1 / f_mc, 2),
        "mejor": {"cores": cores[i_mejor], "speedup": round(speedup[i_mejor], 3)},
        "filas": ultima.get("filas"), "bytes": ultima.get("bytes"), "resultado": ultima.get("resultado"),
        "fases_ultima": ultima.get("fases") or {},
    }


def main():
    ap = argparse.ArgumentParser(description="Tablas y figuras del experimento de escalabilidad")
    ap.add_argument("--resultados", default=os.path.join(BASE, "resultados"))
    args = ap.parse_args()
    res_dir = args.resultados
    with open(os.path.join(res_dir, "escalabilidad.json"), encoding="utf-8") as f:
        datos = json.load(f)
    grupos = series(datos["mediciones"])
    if not grupos:
        raise SystemExit("No hay mediciones válidas en escalabilidad.json")

    resumen_series = [resumir(k, v) for k, v in sorted(grupos.items()) if k[0] != "E4"]
    # ------------------------------------------------------------------ tabla
    filas = []
    for s in resumen_series:
        for i, c in enumerate(s["cores"]):
            filas.append([s["experimento"], s["formato"], c, s["n"][i], s["t_medio"][i], s["t_desv"][i],
                          s["t_min"][i], s["t_proceso_medio"][i], s["speedup"][i], s["eficiencia"][i]])
    with open(os.path.join(res_dir, "escalabilidad_tabla.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["experimento", "formato", "cores", "n", "t_medio", "t_desv", "t_min", "t_proceso_medio",
                    "speedup", "eficiencia"])
        w.writerows(filas)

    print("\nEscalabilidad (tiempo medido dentro del proceso, sin calentamiento)")
    for s in resumen_series:
        print(f"\n{s['descripcion']}  (filas={s['filas']:,}, {s['bytes'] / 1e6:,.0f} MB)"
              if s["filas"] and s["bytes"] else f"\n{s['descripcion']}")
        print("  cores    n   T medio   desv     S(p)   E(p)")
        for i, c in enumerate(s["cores"]):
            print(f"  {c:>5} {s['n'][i]:>4} {s['t_medio'][i]:9.2f} {s['t_desv'][i]:6.2f} "
                  f"{s['speedup'][i]:8.2f} {s['eficiencia'][i]:6.2f}")
        if s["f_amdahl"] is not None:
            smax = f"{s['s_max_amdahl']:.1f}" if s["s_max_amdahl"] else "inf"
            print(f"  Amdahl: f = {s['f_amdahl']:.3f} (mínimos cuadrados), {s['f_amdahl_pmax']:.3f} "
                  f"(solo p = {s['cores'][-1]}); S máx = {smax}")

    # ------------------------------------------------------------------ formatos (E2)
    e2 = {s["formato"]: s for s in resumen_series if s["experimento"] == "E2"}
    formatos = None
    if e2:
        comunes = sorted(set.intersection(*[set(s["cores"]) for s in e2.values()]))
        p_cmp = comunes[-1] if comunes else None
        if p_cmp:
            t_f = {f: s["t_medio"][s["cores"].index(p_cmp)] for f, s in e2.items()}
            t_1 = {f: s["t_medio"][0] for f, s in e2.items()} if all(s["cores"][0] == 1 for s in e2.values()) else {}
            formatos = {"cores": p_cmp, "tiempos": t_f, "tiempos_1core": t_1,
                        "bytes": {f: s["bytes"] for f, s in e2.items()},
                        "filas": {f: s["filas"] for f, s in e2.items()}}
            if "csv" in t_f and "parquet_crudo" in t_f:
                formatos["ratio_csv_parquet"] = round(t_f["csv"] / t_f["parquet_crudo"], 2)
                prep = datos.get("preparacion", {}).get("parquet_crudo")
                ahorro = t_f["csv"] - t_f["parquet_crudo"]
                if prep and ahorro > 0:
                    formatos["conversion_parquet_s"] = prep["segundos"]
                    formatos["consultas_para_amortizar"] = round(prep["segundos"] / ahorro, 2)
            if "csv" in t_f and "csv_gz" in t_f:
                formatos["ratio_gz_csv"] = round(t_f["csv_gz"] / t_f["csv"], 2)
            print(f"\nFormatos con {p_cmp} cores: " + ", ".join(f"{NOMBRE_FORMATO.get(k, k)} {v:.1f} s"
                                                         for k, v in t_f.items()))

    # ------------------------------------------------------------------ volumen (E4)
    e4 = sorted([(k[2], v) for k, v in grupos.items() if k[0] == "E4"])
    volumen = None
    if e4:
        p_vol = max(e4[0][1])
        vs = [v for v, _ in e4]
        tm = [statistics.mean(m["segundos"] for m in g[p_vol]) for _, g in e4]
        td = [statistics.pstdev([m["segundos"] for m in g[p_vol]]) if len(g[p_vol]) > 1 else 0.0 for _, g in e4]
        fl = [g[p_vol][-1]["filas"] for _, g in e4]
        volumen = {"cores": p_vol, "factores": vs, "filas": fl, "t_medio": [round(x, 3) for x in tm],
                   "t_desv": [round(x, 3) for x in td],
                   "filas_por_segundo": [round(f / t) for f, t in zip(fl, tm)]}
        if len(vs) >= 2:
            mx, my = statistics.mean(vs), statistics.mean(tm)
            b = sum((x - mx) * (y - my) for x, y in zip(vs, tm)) / sum((x - mx) ** 2 for x in vs)
            volumen.update({"fijo_s": round(my - b * mx, 3), "por_volumen_s": round(b, 3)})
            # T(4)/T(1) frente a 4: crecimiento sublineal si el coste fijo pesa
            if 1.0 in vs and vs[-1] > 1:
                volumen["ratio_tiempo_max"] = round(tm[-1] / tm[vs.index(1.0)], 3)
        print(f"\nVolumen con {p_vol} cores: " + ", ".join(f"x{v:g} {t:.1f} s" for v, t in zip(vs, tm)))

    # ------------------------------------------------------------------ resumen JSON
    resumen = {"generado": datetime.now().isoformat(timespec="seconds"), "equipo": datos.get("equipo", {}),
               "configuracion": datos.get("configuracion", {}), "preparacion": datos.get("preparacion", {}),
               "series": resumen_series, "formatos": formatos, "volumen": volumen}
    with open(os.path.join(res_dir, "escalabilidad_resumen.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------ figuras
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    paneles = [("Consulta analítica por formato (E2)", [s for s in resumen_series if s["experimento"] == "E2"]),
               ("Limpieza y entrenamiento (E1, E3)", [s for s in resumen_series if s["experimento"] in ("E1", "E3")])]
    paneles = [p for p in paneles if p[1]]
    pmax = max(max(s["cores"]) for s in resumen_series)
    fig, axes = plt.subplots(1, len(paneles), figsize=(5.2 * len(paneles), 3.9), squeeze=False)
    for ax, (titulo, lista) in zip(axes[0], paneles):
        todos = sorted({c for s in lista for c in s["cores"]})
        ax.plot(todos, todos, "--", color=GRIS, lw=1, label="Ideal (S = p)")
        for s in lista:
            col = COLOR.get((s["experimento"], s["formato"]), GRIS)
            ax.plot(s["cores"], s["speedup"], "o-", color=col, lw=1.8, ms=4, label=s["descripcion"][3:])
            ax.annotate(d(s["speedup"][-1], 1), (s["cores"][-1], s["speedup"][-1]), textcoords="offset points",
                        xytext=(6, -3), fontsize=7.5, color=col)
        ax.set_xscale("log", base=2)
        ax.set_xticks(todos)
        ax.set_xticklabels([str(c) for c in todos])
        ax.set_ylim(0, max(todos) * 1.05)
        ax.set_xlabel("Hilos de Spark (local[p])")
        ax.set_ylabel("Speedup S(p) = T(1)/T(p)")
        ax.set_title(titulo, fontsize=9.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(res_dir, "escalabilidad_speedup.png"), dpi=200)
    plt.close(fig)

    if e2:
        orden = [f for f in ["csv_gz", "csv", "csv_rechazados", "parquet_crudo", "parquet_limpio"] if f in e2]
        cores_cmp = sorted(set.intersection(*[set(e2[f]["cores"]) for f in orden]))
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ancho = 0.8 / max(1, len(orden))
        for j, f in enumerate(orden):
            s = e2[f]
            ys = [s["t_medio"][s["cores"].index(c)] for c in cores_cmp]
            es = [s["t_desv"][s["cores"].index(c)] for c in cores_cmp]
            xs = [i + (j - (len(orden) - 1) / 2) * ancho for i in range(len(cores_cmp))]
            ax.bar(xs, ys, ancho * 0.92, yerr=es, color=COLOR[("E2", f)], label=NOMBRE_FORMATO[f],
                   error_kw={"elinewidth": 0.8, "capsize": 2})
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xticks(range(len(cores_cmp)))
        ax.set_xticklabels([f"{c} hilo{'s' if c > 1 else ''}" for c in cores_cmp])
        ax.set_ylabel("Tiempo medio (s, escala log.)")
        ax.set_title("Misma consulta según el formato de los datos", fontsize=9.5)
        ax.grid(axis="y", alpha=0.3, which="both")
        ax.legend(fontsize=7.5, frameon=False, ncol=min(5, len(orden)), loc="upper center",
                  bbox_to_anchor=(0.5, -0.12))
        fig.tight_layout()
        fig.savefig(os.path.join(res_dir, "escalabilidad_formatos.png"), dpi=200)
        plt.close(fig)

    if volumen:
        fig, ax = plt.subplots(figsize=(5.6, 3.6))
        vs, tm = volumen["factores"], volumen["t_medio"]
        ax.errorbar(vs, tm, yerr=volumen["t_desv"], fmt="o-", color=VERDE, lw=1.8, ms=4, capsize=2,
                    label=f"Medido ({volumen['cores']} hilos)")
        if 1.0 in vs:
            t1 = tm[vs.index(1.0)]
            ax.plot(vs, [t1 * v for v in vs], "--", color=GRIS, lw=1, label="Proporcional al volumen")
        for v, t, f in zip(vs, tm, volumen["filas"]):
            ax.annotate((f"{f / 1e6:.1f} M" if f >= 1e6 else f"{f / 1e3:.0f} mil").replace(".", ","), (v, t), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=7)
        ax.set_xlabel("Volumen de datos (veces el CSV de concedidos)")
        ax.set_ylabel("Tiempo medio (s)")
        ax.set_xticks(vs)
        ax.set_xticklabels([f"{v:g}".replace(".", ",") for v in vs])
        fmt_eje(ax, 0)
        ax.set_ylim(0, None)
        ax.set_title("Consulta sobre Parquet al crecer los datos (E4)", fontsize=9.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(res_dir, "escalabilidad_volumen.png"), dpi=200)
        plt.close(fig)

    print(f"\nGuardado en {res_dir}: escalabilidad_tabla.csv, escalabilidad_resumen.json y figuras escalabilidad_*.png")


if __name__ == "__main__":
    main()
