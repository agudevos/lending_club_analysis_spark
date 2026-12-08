# Predicción del impago a 24 meses en préstamos de Lending Club con PySpark

Trabajo final de la parte de Big Data (Spark, semana 10).

- **Autor:** Agustín Devós Bono
- **Asignatura:** Integración, Gestión y Procesamiento de Datos a Gran Escala
- **Máster:** Máster en Ingeniería del Software e Inteligencia Artificial
- **Repositorio:** [URL del repositorio]

## Descripción y pregunta

Con el histórico de préstamos de Lending Club (2007 a 2018T4, 2.260.701 filas y 151 columnas en el CSV de aprobados, más 27.648.741 solicitudes rechazadas) se construye un flujo completo con Apache Spark: perfilado del CSV, limpieza con esquema explícito, análisis exploratorio, prueba de fuga de información, modelos con SparkML y un informe en PDF.

**Pregunta:** usando solo la información disponible en el momento de la solicitud, ¿se puede predecir si un préstamo caerá en impago durante sus primeros 24 meses de vida mejor que con la nota de riesgo que ya asignaba Lending Club (`sub_grade`)?

## Estructura del repositorio

```
.
├── Lending_Club_Spark.ipynb   Notebook principal (todo el flujo, con texto y gráficas)
├── 01_perfil.py               Perfil del CSV original (nulos, tipos, censura)
├── 02_limpieza.py             Limpieza, etiqueta a 24 meses y escritura del Parquet
├── 03_fuga.py                 Prueba de fuga de información (AUC por variable)
├── 04_modelos.py              Modelos SparkML, experimentos A, B y C
├── 05_escalabilidad.py        Experimento de escalabilidad (opcional): speedup con 1 a 16 hilos
├── 06_graficas_escalabilidad.py  Tablas, Amdahl y figuras del experimento de escalabilidad
├── informe.py                 Genera el informe PDF a partir de resultados/
├── analisis_aprobados.md      Análisis de los préstamos aprobados
├── requirements.txt           Dependencias de Python
├── .gitignore
├── data/                      (no incluido, se descarga de Kaggle, ver más abajo)
└── resultados/                CSV y JSON que generan el notebook y los scripts
```

Tras ejecutar el informe aparecen además `informe_lending_club_spark.pdf` e `informe_figuras/`.

## Requisitos

- **Apache Spark 4.2.1** (build `spark-4.2.1-bin-hadoop3`).
- **Java 17 o 21** (`JAVA_HOME` configurado).
- **Python 3.11 o 3.12**.
- **Windows:** `winutils.exe` y `hadoop.dll` en `%HADOOP_HOME%\bin`, con `HADOOP_HOME` definido.
- Variables `PYSPARK_PYTHON` y `PYSPARK_DRIVER_PYTHON` apuntando al Python del entorno virtual. El notebook y los scripts ya las fijan con `sys.executable`, pero conviene definirlas también en el sistema si se lanza Spark por otra vía.
- Memoria recomendada: 16 GB de RAM y 10 GB para el driver (Spark en modo local, el driver hace todo el trabajo).

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux y macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` no instala `pyspark`: se usa la instalación local de Spark. Hay dos opciones:

1. **Instalación local de Spark** (opción usada): definir `SPARK_HOME` (p. ej. `C:\spark-4.2.1-bin-hadoop3`) y añadir a `PYTHONPATH` la carpeta `%SPARK_HOME%\python` y el zip `%SPARK_HOME%\python\lib\py4j-*-src.zip`. La versión de `py4j` de `requirements.txt` (0.10.9.9 por defecto) debe coincidir con la de ese zip; si es otra, edita la línea de `requirements.txt`.
2. **Sin instalación local:** descomentar `pyspark==4.2.1` en `requirements.txt` (y quitar `py4j`, que trae `pyspark` como dependencia) o ejecutar `pip install pyspark==4.2.1`. Sigue necesitando Java.

## Datos

Los datos **no se incluyen** en el repositorio. Descárgalos de Kaggle: <https://www.kaggle.com/datasets/wordsforthewise/lending-club> y descomprime los dos ficheros para que queden exactamente así (la carpeta tiene el nombre en minúsculas y el CSV en su interior conserva la `Q` mayúscula):

```
data/
├── accepted_2007_to_2018q4.csv/
│   └── accepted_2007_to_2018Q4.csv      (1,7 GB)
└── rejected_2007_to_2018q4.csv/
    └── rejected_2007_to_2018Q4.csv      (1,8 GB)
```

Si el notebook se abre desde otra carpeta, no encontrará el CSV y se detiene con un mensaje claro. El Parquet limpio (`data/loans_clean.parquet`) lo genera la limpieza.

## Cómo ejecutar

### Opción 1: notebook (recomendada)

Abre `Lending_Club_Spark.ipynb` desde esta carpeta (en VS Code el kernel parte de la carpeta del notebook), selecciona el kernel del `.venv` y pulsa **Run All**. La primera celda de código contiene la configuración:

| Flag | Valor por defecto | Significado |
|---|---|---|
| `CORES` | `"*"` | Hilos de `local[n]`; `"*"` usa todos |
| `MEMORIA` | `"10g"` | Memoria del driver |
| `MUESTRA` | `None` | `None` = datos completos; `0.05` = 5 % aleatorio (modo prueba) |
| `SEED` | `42` | Semilla de muestreo y particiones |
| `HACER_PERFIL` | `True` | Perfil del CSV original |
| `REUTILIZAR_PARQUET` | `False` | Si el Parquet existe, se omite la limpieza |
| `HACER_RECHAZADOS` | `True` | Análisis del CSV de rechazados |
| `HACER_CONTROL_FUGA` | `True` | Control positivo de la prueba de fuga |
| `HACER_TUNING` | `True` | Ajuste de hiperparámetros de los experimentos B y C (la fase más lenta). Con `False` se reutilizan los JSON de hiperparámetros guardados, pero `tuning_validacion.csv` y los tiempos de ajuste se quedan los de la última ejecución con ajuste: para generar el informe final, ejecutar con `True` |
| `FRAC_TUNING` | `0.25` | Fracción del train para ajustar RF y GBT |

Con `MUESTRA` distinto de `None`, el notebook escribe en `resultados_muestra/` y en un Parquet aparte, sin tocar los resultados completos.

### Opción 2: scripts en orden

Desde esta carpeta, con el entorno virtual activo:

```bash
python 01_perfil.py
python 02_limpieza.py
python 03_fuga.py
python 04_modelos.py
python informe.py
```

Argumentos de cada script (todos opcionales):

| Script | Argumentos |
|---|---|
| `01_perfil.py` | `--cores` (def. `*`), `--mem` (def. `8g`), `--input` (ruta del CSV), `--muestra N` (solo las primeras N filas) |
| `02_limpieza.py` | `--cores`, `--mem` (def. `10g`), `--input` (CSV), `--output` (Parquet de salida), `--resultados` (carpeta de salida), `--muestra` (fracción como `0.05`, igual que el notebook, o N ≥ 1 para las primeras N filas) |
| `03_fuga.py` | `--cores`, `--mem` (def. `10g`), `--input` (Parquet limpio), `--csv` (CSV original para el control positivo), `--resultados`, `--muestra`, `--sin-control` (omite el control positivo, que ahora se hace por defecto) |
| `04_modelos.py` | `--cores`, `--mem` (def. `10g`), `--input` (Parquet limpio), `--resultados`, `--muestra`, `--frac-tuning F` (def. `0.25`), `--experimentos` (def. `ABC`), `--sin-tuning` (reutiliza los JSON de hiperparámetros, como `HACER_TUNING = False`) |
| `05_escalabilidad.py` | `--cores` (def. `1 2 4 8 16`), `--reps` (def. `3`), `--rapido` (1 repetición, hilos `1 4 16`), `--experimentos` (def. `E1 E2 E3 E4`), `--formatos`, `--modelos`, `--volumenes`, `--mem` (def. `10g`), `--particiones` (def. `16`), `--muestra`, `--reanudar`, `--estimar`, `--sin-calentamiento`, `--solo-graficas`, `--sin-graficas`, `--timeout` (def. `3600` s por medición) |

Ejemplos: `python 04_modelos.py --cores 8 --mem 10g` o `python 04_modelos.py --experimentos A`. Los scripts 02 a 04 usan `10g` de driver por defecto, como el notebook. Con `--muestra` escriben en `resultados_muestra/` y en `data/loans_clean_muestra_<M>.parquet` para no pisar los resultados completos. Los scripts no cubren el análisis exploratorio ni el de rechazados, que están solo en el notebook; para generar el informe hace falta haber ejecutado el notebook (escribe `tiempos_notebook.csv` y los CSV del análisis).

Por último, `python informe.py` genera `informe_lending_club_spark.pdf` leyendo `resultados/` (solo necesita `reportlab` y `matplotlib`, no Spark).

### Experimento de escalabilidad

`05_escalabilidad.py` mide cuánto se acelera Spark al pasar de 1 a 16 hilos (`local[p]`) en las fases reales del trabajo, siguiendo el método de la semana 8: speedup S(p) = T(1)/T(p), eficiencia E(p) = S(p)/p y fracción serie de la ley de Amdahl (ajustada por mínimos cuadrados). Necesita el Parquet limpio (`02_limpieza.py` o el notebook) y, para la comparación de formatos, el `.gz` original de Kaggle en `data/accepted_2007_to_2018Q4.csv.gz` (si falta, se omite ese formato).

| Experimento | Qué mide |
|---|---|
| E1 limpieza | CSV de concedidos (1,7 GB) hasta el Parquet limpio, con las reglas de `02_limpieza.py` sin los recuentos ni los `assert` |
| E2 consulta | La misma consulta (ventana y agregación por año y nota) sobre CSV, CSV `.gz` (no divisible), Parquet crudo (el mismo CSV en Parquet), Parquet limpio y el CSV de rechazados (27,6 millones de filas) |
| E3 modelo | Pipeline de `04_modelos.py` + regresión logística (regParam 0,0001) y GBT (maxDepth 2, maxIter 50), partición 80/20 y AUC en test |
| E4 volumen | La consulta de E2 sobre Parquet con 0,25 / 0,5 / 1 / 2 / 4 veces los datos, con el máximo de hilos |

Cada medición se ejecuta en un proceso Spark nuevo (sin caché de la anterior), con una ejecución de calentamiento descartada por experimento y el mismo reparto en 16 tareas para todo p.

```bash
python 05_escalabilidad.py --estimar     # plan y duración estimada, sin ejecutar nada
python 05_escalabilidad.py               # todo: 3 repeticiones, hilos 1 2 4 8 16 (unas 1 h 50 min)
python 05_escalabilidad.py --rapido      # 1 repetición, hilos 1 4 16 (unos 30 min)
python 05_escalabilidad.py --reanudar    # continúa una ejecución cortada sin repetir lo medido
python 05_escalabilidad.py --solo-graficas   # regenera tablas y figuras
```

Otras opciones: `--reps N`, `--cores 1 4 16`, `--experimentos E2 E4`, `--formatos csv csv_gz parquet_crudo`, `--modelos LR`, `--volumenes 0.5 1 2`, `--mem 10g`, `--particiones 16`, `--muestra 0.05` (prueba funcional en `resultados_muestra/`; los tiempos no son representativos). Conviene ejecutarlo con el portátil enchufado y sin otras aplicaciones pesadas abiertas. La primera vez convierte el CSV a Parquet crudo en `data/escalabilidad/` (unos 0,4 GB, menos de un minuto), que se puede borrar al terminar.

Al acabar llama a `06_graficas_escalabilidad.py`, que calcula las tablas y las figuras. Si existe `resultados/escalabilidad_resumen.json`, `informe.py` puede incluir una sección "5.10 Escalabilidad" (parche opcional).

## Qué genera cada paso (`resultados/`)

| Paso | Salidas principales |
|---|---|
| Perfil (`01_perfil.py`, sección 2 del notebook) | `perfil_columnas.csv`, `top_valores.csv`, `loan_status.csv`, `filas_basura.csv`, `terminados_por_anio.csv`, `perfil_resumen.json` |
| Limpieza (`02_limpieza.py`, sección 3) | `data/loans_clean.parquet`, `recuentos_limpieza.csv` y `.json`, `decision_columnas.csv`, `conversiones.csv`, `imputaciones.csv`, `rangos_finales.csv`, `columnas_finales.json`, `etiqueta_resumen.json` (corte, horizonte, filas y tasa de impago de la etiqueta) |
| Análisis exploratorio (secciones 4 y 5) | `tasa_impago_grade.csv`, `tasa_impago_anio.csv`, `tasa_impago_purpose.csv`, `censura_por_anio.csv` (tasa a 24 meses frente a tasa entre terminados), `rechazados_por_anio.csv` |
| Fuga (`03_fuga.py`, sección 6) | `auc_por_variable.csv`, `auc_control_fuga.csv` |
| Modelos (`04_modelos.py`, sección 7) | `metricas_modelos.csv`, `curvas_roc.csv`, `importancia_variables.csv`, `tuning_validacion.csv`, `mejores_hiperparametros.json` (B), `mejores_hiperparametros_C.json`, `particiones.json`, `tiempos_modelos.csv` |
| Notebook completo | `tiempos_notebook.csv` |
| Escalabilidad (`05_escalabilidad.py` y `06_graficas_escalabilidad.py`) | `escalabilidad.json` (tiempos crudos, se guarda tras cada medición), `escalabilidad.csv` (experimento, formato, cores, rep, segundos, filas, bytes...), `escalabilidad_tabla.csv` (tiempo medio, desviación, speedup y eficiencia), `escalabilidad_resumen.json` (speedup, eficiencia y f de Amdahl por experimento, formatos y volumen), `escalabilidad_speedup.png`, `escalabilidad_formatos.png`, `escalabilidad_volumen.png` |
| `informe.py` | `informe_lending_club_spark.pdf`, `informe_figuras/` |

## Tiempos aproximados

Medidos en un portátil con Ryzen 7 5700U (16 hilos), 16 GB de RAM y 10 GB de driver, Windows:

- Notebook completo con datos completos: unos **86 minutos** (medido en la ejecución final). La fase más lenta es el ajuste de hiperparámetros (random forest y GBT).
- Modo prueba, `MUESTRA = 0.05` (o `--muestra 0.05` en `04_modelos.py`): unos minutos, útil para comprobar que el entorno funciona antes de lanzar la ejecución completa. Las cifras de una muestra no son comparables con las completas.
- Experimento de escalabilidad (`05_escalabilidad.py`): unas 1 h 50 min con los valores por defecto y unos 30 min con `--rapido` (estimación; `--estimar` la muestra para cualquier combinación de opciones).
- `informe.py`: unos segundos.

Los tiempos reales de cada fase quedan en `resultados/tiempos_notebook.csv` y `resultados/tiempos_modelos.csv`.

## Metodología (resumen)

1. **Lectura con esquema explícito** de todo el CSV como texto, con conversión posterior contando cada fallo, y eliminación de las filas basura (líneas resumen sin `id` numérico).
2. **Etiqueta a 24 meses.** `label = 1` si el préstamo acaba en un estado malo (`Charged Off`, `Default`, `Does not meet the credit policy. Status:Charged Off` o `Late (31-120 days)`) **y** el impago se produce antes del mes 24 (se estima con la fecha del último pago y con las cuotas pagadas, y se toma el menor de los dos). Solo se usan préstamos emitidos al menos 28 meses antes de la última fecha de datos (24 de horizonte más 4 de margen de maduración). Así se evita el sesgo de censura de quedarse solo con préstamos terminados, que infrarrepresenta los impagos de los años recientes. Entran todos los estados (también `Current`). Es un horizonte fijo, como en riesgo de crédito; el modelo predice el "impago en los dos primeros años", no el impago a lo largo de toda la vida del préstamo. Las columnas auxiliares de la etiqueta se eliminan y se comprueba que no entran como variables.
3. **Variables:** solo información disponible en la solicitud (se descartan las columnas posteriores a la concesión) y prueba de fuga con el AUC de cada variable por separado.
4. **Particiones:**
   - **B, aleatoria 80/20** (seed 42), con ajuste de hiperparámetros mediante `TrainValidationSplit`.
   - **A**, mismos datos con parámetros por defecto, con y sin pesos de clase.
   - **C, temporal:** entrenamiento con 2012-2015 y test con 2016. Los hiperparámetros se eligen con validación temporal (entrenar con 2012-2014 y evaluar en 2015) y después se reentrena con 2012-2015.
5. **Modelos:** regresión logística (interpretable, sin `grade` y con `sub_grade`, regularizada), árbol de decisión, random forest y GBT. El preprocesado (imputación de `mths_since_recent_bc`, `StringIndexer`, codificación, escalado) se ajusta solo con el train de cada experimento.
6. **Referencia:** la propia nota `sub_grade` de Lending Club usada como puntuación.
7. **Métricas:** AUC ROC, AUC PR (relevante porque el impago es la clase minoritaria), accuracy, precisión, recall y F1 de la clase impago, y matriz de confusión con umbral 0,5. Las cifras finales de la versión actual se escriben en `resultados/metricas_modelos.csv` y en el informe.

## Licencia y uso de los datos

El código de este repositorio se ha desarrollado como trabajo académico. Los datos de Lending Club **no se redistribuyen**: cada usuario debe descargarlos de Kaggle y aceptar las condiciones de uso que figuren en la página del dataset. Los resultados tienen fines docentes y no constituyen un modelo de riesgo de crédito para uso real.
