> **Nota: documento de la versión 1, superado.** Este análisis se hizo con la etiqueta antigua (solo préstamos terminados: 1.277.459 filas, 20,21 % de impago) y la partición temporal 2012-2014 → 2015 a 36 meses. La versión final usa la etiqueta de impago a 24 meses (1.215.056 filas, 12,77 %), descrita en el informe y en el notebook. Se conserva porque la clasificación y justificación de las 151 columnas y las reglas de limpieza siguen siendo válidas. Las cifras de filas, tasas y particiones de este documento no son las finales.

# Análisis del dataset de préstamos aprobados de Lending Club (2007 a 2018Q4)

Trabajo final de Big Data (Spark). Objetivo: preparar los préstamos concedidos para entrenar clasificadores SparkML (LogisticRegression, DecisionTree, RandomForest, GBT) que predigan, **en el momento de la solicitud**, si un préstamo acabará impagado.

- `label = 1`: Charged Off / Default (impago)
- `label = 0`: Fully Paid (pagado)

Todas las cifras de este informe se han medido sobre el fichero completo `accepted_2007_to_2018Q4.csv` (1,7 GB, 151 columnas). Los scripts `01_perfil.py`, `02_limpieza.py` y `03_fuga.py` regeneran estas cifras en la carpeta `resultados/`.

## 0. Resumen

| Concepto | Valor |
|---|---|
| Filas del CSV (sin cabecera) | 2.260.701 |
| Filas basura (líneas resumen, id no numérico) | 33 |
| Préstamos reales | 2.260.668 |
| Préstamos terminados (entran en el estudio) | 1.348.099 |
| Préstamos en la tabla final limpia | **1.277.459** |
| Tasa de impago final | **20,21 %** |
| Columnas originales | 151 |
| Features finales | **65** (8 categóricas + 57 numéricas) |
| Columnas eliminadas por fuga | 38 |
| Partición temporal sugerida | train 2012-2015: 758.810 filas (18,71 % impago); test 2016-2018: 518.649 filas (22,42 % impago) |

Hallazgos importantes:

1. **El CSV contiene 33 filas basura** repartidas por el fichero (no solo al final): son las líneas resumen de cada fichero trimestral original (`Total amount funded in policy code 1: 6417608175`, `Loans that do not meet the credit policy`). Tienen `id` no numérico y el resto de campos vacíos.
2. **El 40 % de los préstamos aún no ha terminado** (`Current`, `Late`, `In Grace Period`) y no tiene etiqueta.
3. **Censura temporal**: en 2018 solo ha terminado el 11,4 % de los préstamos emitidos, en 2017 el 38,2 % y en 2016 el 67,5 %. Los préstamos de esos años que ya han terminado son un subconjunto sesgado (prepagos rápidos e impagos tempranos). Esto afecta directamente a la partición train hasta 2015 / test 2016-2018 (ver punto 2.4).
4. **En esta versión de Kaggle `int_rate` y `revol_util` ya vienen como número** (`13.99`, `29.7`), sin `%`. Los textos a convertir son `term`, `emp_length`, `issue_d` y `earliest_cr_line`. El script limpia igualmente el `%` por si se usa otra versión del dataset.
5. **Las anomalías de `dti` (999, nulos, > 100) y de `annual_inc = 0` son todas solicitudes conjuntas (Joint App)**: para ellas el valor individual no representa la solicitud. Se resuelven usando `dti_joint` y `annual_inc_joint`, sin perder filas.
6. **Prueba de fuga**: ninguna de las 65 features supera AUC 0,75 por sí sola. Las más fuertes son `sub_grade` (0,690), `int_rate` (0,684) y `grade` (0,681), lo esperable para una puntuación de riesgo real. En cambio, las columnas eliminadas por fuga sí se disparan: `last_fico_range_high` 0,939, `total_rec_prncp` 0,875, `recoveries` 0,841.

## 1. Columnas útiles y fuga de información

### 1.1 Criterio

Cada una de las 151 columnas se ha clasificado en una de estas categorías (la tabla completa columna por columna está en el Anexo A y en `resultados/decision_columnas.csv`):

| Decisión | Nº columnas | Criterio |
|---|---|---|
| (a) Feature numérica | 54 (+3 derivadas) | Conocida en la solicitud: datos del solicitante, del préstamo pedido o del informe de buró de crédito en esa fecha |
| (a) Feature categórica | 8 | Igual, de tipo texto con pocas categorías |
| Derivar y descartar | 5 | Se usan para construir otra columna: `earliest_cr_line`, `fico_range_low/high`, `annual_inc_joint`, `dti_joint` |
| Fecha (no feature) | 1 | `issue_d`: necesaria para la partición temporal |
| Id (no feature) | 1 | `id`: trazabilidad; también detecta las filas basura |
| Etiqueta | 1 | `loan_status` |
| (b) Fuga | 38 | Se conocen después de conceder el préstamo o dependen del resultado |
| (c) y (d) Eliminar | 43 | Identificadores, texto libre, constantes, redundantes o con demasiados nulos |

### 1.2 (b) Columnas con fuga eliminadas (38)

Todas describen lo que pasó **después** de la concesión. Usarlas sería hacer trampa: el modelo aprendería el resultado en vez de predecirlo.

| Grupo | Columnas | Por qué es fuga |
|---|---|---|
| Pagos y saldo | `out_prncp`, `out_prncp_inv`, `total_pymnt`, `total_pymnt_inv`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d` | Historial de pagos posterior; un préstamo pagado tiene `total_rec_prncp = loan_amnt` |
| Recobro | `recoveries`, `collection_recovery_fee` | Solo son distintos de 0 si hay impago |
| Buró posterior | `last_credit_pull_d`, `last_fico_range_high`, `last_fico_range_low` | FICO consultado después; cae cuando el cliente deja de pagar (AUC 0,94 por sí solo) |
| Plan de pagos | `pymnt_plan` | Plan posterior; además constante `n` en terminados |
| Dificultades (hardship) | `hardship_flag`, `hardship_type`, `hardship_reason`, `hardship_status`, `deferral_term`, `hardship_amount`, `hardship_start_date`, `hardship_end_date`, `payment_plan_start_date`, `hardship_length`, `hardship_dpd`, `hardship_loan_status`, `orig_projected_additional_accrued_interest`, `hardship_payoff_balance_amount`, `hardship_last_payment_amount` | Programa de aplazamiento solicitado durante la vida del préstamo (99,6 % nulos) |
| Acuerdos de deuda | `debt_settlement_flag`, `debt_settlement_flag_date`, `settlement_status`, `settlement_date`, `settlement_amount`, `settlement_percentage`, `settlement_term` | Acuerdo tras el impago |

**Variables asignadas por Lending Club (válidas, pero se documenta):** `int_rate`, `grade`, `sub_grade`, `installment` e `initial_list_status` las fija Lending Club al aprobar el préstamo, antes de que empiece a pagarse. Son conocidas antes del resultado, así que no son fuga. Pero conviene decirlo en el informe: `grade/sub_grade/int_rate` son la salida del propio modelo de riesgo de Lending Club, y por eso son las variables individuales más predictivas (AUC 0,68 a 0,69). Una opción para el informe es entrenar con y sin ellas para medir cuánto aporta el resto de variables.

### 1.3 (c) Identificadores, texto libre e inútiles

| Columna | Decisión | Evidencia |
|---|---|---|
| `id` | Se conserva fuera de features | Único en la tabla final (1.277.459 ids distintos, comprobado con assert) |
| `member_id` | Eliminar | 100 % nulo |
| `url` | Eliminar | Contiene el id |
| `desc` | Eliminar | Texto libre, 90,7 % nulo en terminados |
| `emp_title` | Eliminar | Texto libre, unos 540.000 valores distintos |
| `title` | Eliminar | Texto libre (62.754 distintos), duplica `purpose` |
| `zip_code` | Eliminar | Truncado a 3 dígitos (`190xx`), 1.000 valores; `addr_state` lo resume |
| `policy_code` | Eliminar | Constante (`1.0` en el 100 % de filas) |
| `funded_amnt` | Eliminar | Redundante con `loan_amnt` (solo difiere en 2.062 de 1,35 M filas) |
| `funded_amnt_inv` | Eliminar | Parte aportada por inversores; redundante y del lado del inversor |
| `fico_range_high` | Derivar | Siempre `fico_range_low + 4`: se sustituyen ambas por `fico_score` = media |
| `disbursement_method` | Eliminar | `DirectPay` solo aparece desde 2016 (6.900 filas): nunca se vería en train (hasta 2015) |

### 1.4 (d) Columnas con demasiados nulos

| Bloque | Columnas | % nulos en terminados | Decisión |
|---|---|---|---|
| "Meses desde" un evento negativo | `mths_since_last_delinq` (50,4 %), `mths_since_last_record` (83,0 %), `mths_since_last_major_derog` (73,8 %), `mths_since_recent_bc_dlq` (76,3 %), `mths_since_recent_revol_delinq` (66,6 %) | > 50 % | Eliminar. El nulo significa "nunca ocurrió"; esa información ya la recogen `delinq_2yrs`, `pub_rec`, `num_accts_ever_120_pd` y `pct_tl_nvr_dlq` |
| Variables de buró añadidas a finales de 2015 | `open_acc_6m`, `open_act_il`, `open_il_12m`, `open_il_24m`, `mths_since_rcnt_il`, `total_bal_il`, `il_util`, `open_rv_12m`, `open_rv_24m`, `max_bal_bc`, `all_util`, `inq_fi`, `total_cu_tl`, `inq_last_12m` | 60 a 66 % | Eliminar. Son 100 % nulas hasta 2014 y 95 % nulas en 2015: con la partición temporal el train sería casi todo nulo |
| Co-solicitante (joint / sec_app) | `annual_inc_joint`, `dti_joint`, `verification_status_joint`, `revol_bal_joint` y los 13 `sec_app_*` | 98,1 a 99,5 % | Eliminar. Solo existen en Joint App (1,9 % de terminados). `annual_inc_joint` y `dti_joint` se usan antes para corregir `annual_inc` y `dti` de esas solicitudes (punto 4.3). El hecho de ser conjunta queda en `application_type` |

## 2. Préstamos terminados y etiqueta

### 2.1 Distribución completa de `loan_status`

| loan_status | Filas | ¿Entra? | label |
|---|---|---|---|
| Fully Paid | 1.076.751 | sí | 0 |
| Current | 878.317 | no | |
| Charged Off | 268.559 | sí | 1 |
| Late (31-120 days) | 21.467 | no | |
| In Grace Period | 8.436 | no | |
| Late (16-30 days) | 4.349 | no | |
| Does not meet the credit policy. Status:Fully Paid | 1.988 | sí | 0 |
| Does not meet the credit policy. Status:Charged Off | 761 | sí | 1 |
| Default | 40 | sí | 1 |
| (nulo: filas basura) | 33 | no | |
| **Total** | **2.260.701** | | |

### 2.2 Decisión

- **Entran** los estados con resultado definitivo: `Fully Paid`, `Charged Off`, `Default` y los dos `Does not meet the credit policy. Status:...`. Estos últimos son préstamos de 2007 a 2010 concedidos con una política de crédito antigua; su resultado es tan definitivo como el de los demás, así que se etiquetan según el sufijo. En la práctica desaparecen después en el filtro de bloque de buró (punto 4.2), porque son anteriores a 2012.
- **`Default` se etiqueta como 1** (impago), como pide el enunciado. Son solo 40 filas (de 2014 a 2018); en Lending Club un préstamo en Default pasa a Charged Off poco después.
- **No entran** `Current`, `In Grace Period` y `Late`: su resultado aún no se conoce. Etiquetar `Late` como impago sería inventar la etiqueta.
- Etiqueta consecutiva desde 0: `label ∈ {0, 1}`, tipo entero.

Préstamos terminados: **1.348.099**, de los cuales 269.360 impagos (**19,98 %**).

### 2.3 Sanidad de la etiqueta (tabla final, 1.277.459 filas)

| grade | Préstamos | Tasa de impago |
|---|---|---|
| A | 218.398 | 6,00 % |
| B | 371.199 | 13,42 % |
| C | 367.670 | 22,62 % |
| D | 192.019 | 30,75 % |
| E | 89.154 | 39,02 % |
| F | 30.357 | 45,84 % |
| G | 8.662 | 50,76 % |
| **Total** | **1.277.459** | **20,21 %** |

La tasa global (~20 %) y el crecimiento monótono de A a G confirman que la etiqueta está bien construida. `02_limpieza.py` lo comprueba con assert.

### 2.4 Censura temporal: aviso importante para la partición train/test

| Año de emisión | Préstamos emitidos | Terminados | % terminados | Impago en terminados (tabla final) |
|---|---|---|---|---|
| 2007 a 2012 | 95.902 | 95.902 | 100 % | 15,6 % (2012) |
| 2013 | 134.814 | 134.804 | 100 % | 15,6 % |
| 2014 | 235.629 | 223.103 | 94,7 % | 18,5 % |
| 2015 | 421.095 | 375.546 | 89,2 % | 20,2 % |
| 2016 | 434.407 | 293.105 | 67,5 % | 23,3 % |
| 2017 | 443.579 | 169.321 | 38,2 % | 23,1 % |
| 2018 | 495.242 | 56.318 | 11,4 % | 15,8 % |

El dataset se cortó a finales de 2018. Un préstamo a 36 meses emitido en 2017 solo puede estar terminado si se prepagó o si entró en impago muy pronto. Por tanto, los terminados de 2016 a 2018 no son una muestra representativa de esos años: el 15,8 % de 2018 está dominado por prepagos rápidos, y el 23 % de 2016 y 2017 está inflado por los impagos tempranos, que terminan antes que los préstamos que se pagan a su ritmo. En préstamos a 60 meses solo había terminado el 67 % de los de 2015 y el 55 % de los de 2016.

Recomendación para el plan de SparkML:

- Se puede usar la partición pedida (train hasta 2015, test 2016-2018), pero hay que documentar que el test está sesgado y que su tasa de impago (22,4 %) es distinta de la de train (18,7 %).
- Alternativa más limpia: entrenar con 2012-2014 y probar con 2015 solo en préstamos a 36 meses, que están terminados al 99,9 %. El Parquet conserva `issue_d`, `issue_year` y `term_months` para poder hacer ambas cosas.

## 3. Tipos de datos

### 3.1 Formatos textuales encontrados

Valores medidos sobre los 2.260.668 préstamos reales. "Fallos con cast ingenuo" = valores no nulos que darían null con `cast("double")` directo.

| Columna | Formato original (top valores) | Fallos con cast ingenuo | Conversión aplicada | Tipo final |
|---|---|---|---|---|
| `term` | `" 36 months"` (71,2 %), `" 60 months"` (28,8 %); con espacio inicial | 2.260.668 (100 %) | `trim` + `regexp_extract("^(\d+)\s*months$")` | `term_months` double (36/60) |
| `emp_length` | `10+ years` (33,0 %), `2 years`, `< 1 year`, `3 years`, `1 year`... nulo 6,5 % | 2.113.761 (100 % de no nulos) | `< 1 year`→0, `N year(s)`→N, `10+ years`→10, `n/a`/nulo→nulo (y luego imputación) | `emp_length_years` double 0-10 |
| `issue_d` | `Mon-YYYY` (`Dec-2015`), 136 meses distintos | 100 % | `try_to_timestamp(..., "MMM-yyyy")` → fecha día 1 | date |
| `earliest_cr_line` | `Mon-YYYY` (`Aug-2001`), 29 nulos (todos de 2007) | 100 % | igual que `issue_d` | se usa para `credit_hist_months` |
| `int_rate` | `13.99` (número, sin `%` en esta versión) | 0 | quitar `%` si lo hay y `try_cast` | double |
| `revol_util` | `29.7` (número, sin `%`), 0,08 % nulos | 0 | quitar `%` si lo hay y `try_cast` | double |
| `grade`, `sub_grade` | `A`-`G`, `A1`-`G5` (7 y 35 valores) | texto | `trim` | string (categórica) |
| `home_ownership` | MORTGAGE, RENT, OWN, ANY (286), OTHER (182), NONE (53) en terminados | texto | `trim`; ANY/OTHER/NONE → `OTHER` (0,03 %) | string |
| `verification_status` | Source Verified, Verified, Not Verified | texto | `trim` | string |
| `purpose` | 14 valores (debt_consolidation 58 %) | texto | `trim` | string |
| `addr_state` | 51 valores | texto | `trim` | string |
| `application_type` | Individual, Joint App | texto | `trim` | string |
| `initial_list_status` | w, f | texto | `trim` | string |
| Resto de numéricas (50) | número en texto (`3600.0`) | 0 | `try_cast("double")` | double |

Columnas que deberían ser numéricas y contienen cadenas: solo `term` y `emp_length`. Las fechas `issue_d` y `earliest_cr_line` también requieren conversión. Todas las demás columnas numéricas convierten al 100 % (perfil: `valores_no_numericos = 0`).

### 3.2 Esquema y comprobación de casts

`02_limpieza.py` declara un `StructType` con las 151 columnas como `StringType` (todo es "dudoso": hay filas basura, textos y fechas) y convierte después. Spark 4 tiene ANSI activado por defecto, así que un `cast` normal lanzaría una excepción; con ANSI desactivado devolvería null sin avisar. Por eso se usa `try_cast` / `try_to_timestamp`, y para cada una de las 60 columnas convertidas se cuenta:

`(valor original no nulo) AND (valor convertido nulo)` → debe ser 0 (assert).

Resultado sobre los 1.348.099 terminados: **0 casts fallidos en las 60 columnas** (`resultados/conversiones.csv`). En `emp_length` el valor `n/a` se acepta como ausencia legítima (en esta versión del CSV no aparece: los desconocidos vienen como celda vacía).

Además se comprueba con assert que la cabecera real del CSV coincide con el esquema declarado.

### 3.3 Columnas derivadas

| Columna | Cálculo | Rango final |
|---|---|---|
| `term_months` | de `term` | 36 / 60 |
| `emp_length_years` | de `emp_length`, nulo → 0 | 0 a 10 |
| `emp_length_desconocida` | 1 si `emp_length` era nulo | 0 / 1 (6,0 % de unos) |
| `fico_score` | `(fico_range_low + fico_range_high) / 2` | 662 a 847,5 |
| `credit_hist_months` | `months_between(issue_d, earliest_cr_line)` redondeado | 36 a 999 meses |
| `issue_year` | `year(issue_d)` | 2012 a 2018 (no es feature) |

## 4. Nulos y valores imposibles

### 4.1 Patrón de nulos por año

Los nulos no son aleatorios: dependen de cuándo empezó Lending Club a guardar cada variable.

| Año | Terminados | % nulo `tot_cur_bal` (y ~35 columnas de buró) | % nulo `mths_since_recent_inq` | % nulo `open_acc_6m` | % nulo `emp_length` |
|---|---|---|---|---|---|
| 2007 a 2011 | 42.535 | 100 % | 100 % | 100 % | 0 a 3,5 % |
| 2012 | 53.367 | 52,0 % | 24,9 % | 100 % | 3,6 % |
| 2013 | 134.804 | 0 % | 10,8 % | 100 % | 4,4 % |
| 2014 | 223.103 | 0 % | 9,0 % | 100 % | 5,2 % |
| 2015 | 375.546 | 0 % | 10,3 % | 95,0 % | 5,9 % |
| 2016 | 293.105 | 0 % | 9,3 % | 0 % | 6,4 % |
| 2017 | 169.321 | 0 % | 9,1 % | 0 % | 7,2 % |
| 2018 | 56.318 | 0 % | 8,3 % | 0 % | 8,8 % |

### 4.2 Reglas de filas y recuentos

Tabla generada por `02_limpieza.py` (`resultados/recuentos_limpieza.csv`):

| # | Paso | Filas | Descartadas | Motivo |
|---|---|---|---|---|
| 1 | Filas leídas | 2.260.701 | 0 | CSV original sin cabecera |
| 2 | Sin filas basura | 2.260.668 | 33 | id no numérico (`Total amount funded...`) |
| 3 | Solo terminados | 1.348.099 | 912.569 | Current, Late, In Grace Period: resultado desconocido |
| 4 | Tipos convertidos | 1.348.099 | 0 | solo conversión (0 casts fallidos) |
| 5 | Con bloque de buró | 1.277.823 | 70.276 | `tot_cur_bal` y el resto del buró nulos (préstamos 2007-2012) |
| 6 | dti válido (0-100) | 1.277.819 | 4 | 3 Joint App sin `dti_joint` y 1 dti = -1 |
| 7 | annual_inc > 0 | 1.277.819 | 0 | los 361 ingresos = 0 eran Joint App, ya corregidos |
| 8 | earliest_cr_line válida | 1.277.819 | 0 | fecha nula o posterior a la emisión |
| 9 | revol_util imputable | 1.277.658 | 161 | `revol_util` nulo con `revol_bal` > 0 |
| 10 | revol_util ≤ 150 | 1.277.638 | 20 | uso revolving > 150 % (máximo 892,3) |
| 11 | Sin nulos residuales raros | 1.277.459 | 179 | nulos en `inq_last_6mths`, `avg_cur_bal`, `mo_sin_old_rev_tl_op`, `mo_sin_rcnt_rev_tl_op`, `num_rev_accts`, `pct_tl_nvr_dlq` |
| 12 | Tabla final | 1.277.459 | 0 | imputación y derivadas |

Pérdida total tras quedarse con los terminados: 70.655 filas (5,2 %), casi todas en el paso 5.

**Por qué se eliminan las filas 2007-2012 sin buró (paso 5) en vez de las columnas o imputar:** son 70.276 filas (5,2 %) que tienen nulas a la vez unas 35 columnas de buró (`tot_cur_bal`, `total_rev_hi_lim`, `num_*`, `mo_sin_*`, `bc_util`...). Desde 2013 esas columnas están completas. Imputar 35 columnas a la vez para el 5 % de filas inventaría casi todo su perfil de buró. Eliminar las columnas tiraría la información de buró del 95 % restante. Con la partición temporal el train sigue teniendo 758.810 filas de 2012-2015. Este filtro elimina también los 2.749 `Does not meet the credit policy` (todos de 2007-2010) y los 29 `earliest_cr_line` nulos (de 2007).

### 4.3 Valores imposibles encontrados y decisión

Medidos sobre los 1.348.099 terminados:

| Columna | Rango esperado | Observado | Decisión |
|---|---|---|---|
| `loan_amnt` | 500 a 40.000 | 500 a 40.000 (tras limpiar: 1.000 a 40.000) | OK, assert |
| `int_rate` | ~5 a 31 | 5,31 a 30,99 | OK, assert 5 a 31 |
| `term` | 36 / 60 | solo 36 y 60 | OK, assert |
| `fico_range_low/high` | 300 a 850 | 610 a 850; high = low + 4 en el 100 % | `fico_score` = media; assert 300 a 850 |
| `annual_inc` | > 0 | 361 filas con 0, todas Joint App; máximo 10.999.200 | Joint App → `annual_inc_joint` (mín. 11.000). Máximo plausible: se conserva (sugerencia: log para LR) |
| `dti` | ≥ 0 | 2 negativos (-1), 38 con 999, 533 > 100, 374 nulos. **Todos los 999, > 100 y nulos son Joint App**; en individuales el máximo es 49,96 | Joint App → `dti_joint` (máx. 69,49). Se eliminan las 4 filas que siguen inválidas. Assert 0 a 100 |
| `revol_util` | 0 a ~100 | 4.714 > 100, 20 > 150, máximo 892,3; 897 nulos | Se permite > 100 (saldo por encima del límite es posible); > 150 se elimina (20 filas). Nulo con `revol_bal` = 0 → 0; nulo con saldo > 0 → fila eliminada (161) |
| `bc_util` | ≥ 0 | 0 a 339,6 (20.943 > 100) | Se conserva (uso por encima del límite); assert ≥ 0 |
| `mo_sin_old_il_acct` | ≥ 0 | 0 a 999 | 999 parece un tope de LC; se conserva (afecta poco a árboles) |
| `total_rev_hi_lim`, `tot_hi_cred_lim` | ≥ 0 | máx. 9.999.999 | Valor tope de LC; se conserva |
| `funded_amnt_inv` | > 0 | 233 filas con 0 | Columna eliminada |
| `earliest_cr_line` | anterior a `issue_d` | 0 casos posteriores | assert implícito en el filtro |

### 4.4 Imputaciones (sobre las 1.277.459 filas finales)

VectorAssembler falla con nulos, así que toda feature debe quedar sin nulos. Solo se imputa cuando el nulo tiene un significado claro. Se usan constantes para no filtrar información del test; la única mediana se calcula solo con train (issue_year ≤ 2015).

| Columna | Filas imputadas | % | Valor | Por qué |
|---|---|---|---|---|
| `emp_length_years` | 76.468 | 5,99 | 0 + `emp_length_desconocida = 1` | El 99 % de estos nulos tampoco tiene `emp_title`: probablemente sin empleo declarado. El indicador conserva la información |
| `mths_since_recent_inq` | 124.070 | 9,71 | 25 | El 99,99 % de estos nulos tiene `inq_last_6mths = 0`: no hubo consultas en la ventana de 24 meses. 25 es el tope observado |
| `num_tl_120dpd_2m` | 49.873 | 3,90 | 0 | El 99,9 % de los no nulos vale 0 (moda) |
| `mo_sin_old_il_acct` | 38.036 | 2,98 | 0 | El 99,9 % tiene `num_il_tl = 0`: no tiene cuentas a plazos |
| `bc_util` | 14.164 | 1,11 | 0 | `total_bc_limit = 0`: sin límite de tarjeta |
| `percent_bc_gt_75` | 13.933 | 1,09 | 0 | Sin tarjetas con saldo |
| `bc_open_to_buy` | 13.521 | 1,06 | 0 | `total_bc_limit = 0`: sin crédito disponible |
| `mths_since_recent_bc` | 12.643 | 0,99 | 14 (mediana de train) | Sin significado claro; mediana calculada solo con train |
| `revol_util` | 592 | 0,05 | 0 | `revol_bal = 0`: sin uso revolving |

Columnas con nulos residuales muy raros (< 0,02 %), para las que se elimina la fila en vez de imputar: `inq_last_6mths`, `avg_cur_bal`, `mo_sin_old_rev_tl_op`, `mo_sin_rcnt_rev_tl_op`, `num_rev_accts`, `pct_tl_nvr_dlq` (179 filas en total).

### 4.5 Validaciones finales (assert en `02_limpieza.py`)

| Validación | Resultado |
|---|---|
| Ningún nulo ni NaN en id, issue_d, issue_year, label y las 65 features | OK (69 columnas) |
| `id` único | OK (1.277.459 distintos) |
| Rangos de negocio (`resultados/rangos_finales.csv`): loan_amnt 500-40.000, int_rate 5-31, term {36,60}, fico 300-850, dti 0-100, revol_util 0-150, pct 0-100, emp_length 0-10, annual_inc > 0, resto ≥ 0 | OK (58 columnas) |
| grade ⊂ {A..G} | OK |
| Tasa de impago entre 15 % y 25 % | OK (20,21 %) |
| Tasa creciente de A a G | OK |
| Más de 1 millón de filas finales | OK |
| 0 casts fallidos | OK (60 columnas) |

## 5. Prueba de fuga (`03_fuga.py`)

Para cada feature se mide el AUC que consigue ella sola: en las numéricas el propio valor es la puntuación (se informa `max(AUC, 1 - AUC)`); en las categóricas cada categoría se sustituye por su tasa de impago aprendida en train y se evalúa en todo el conjunto y en test. Umbral de sospecha: AUC > 0,75.

**Resultado: ninguna feature sospechosa.** Las 10 primeras:

| Variable | Tipo | AUC | AUC en test (2016-2018) |
|---|---|---|---|
| `sub_grade` | categórica | 0,690 | 0,687 |
| `int_rate` | numérica | 0,684 | 0,685 |
| `grade` | categórica | 0,681 | 0,678 |
| `term_months` | numérica | 0,595 | 0,571 |
| `fico_score` | numérica | 0,591 | 0,599 |
| `dti` | numérica | 0,578 | 0,577 |
| `acc_open_past_24mths` | numérica | 0,571 | 0,552 |
| `bc_open_to_buy` | numérica | 0,563 | 0,575 |
| `verification_status` | categórica | 0,561 | 0,573 |
| `num_tl_op_past_12m` | numérica | 0,560 | 0,544 |

Lista completa en `resultados/auc_por_variable.csv`.

**Control positivo** (`--control`): se leen del CSV original algunas columnas eliminadas por fuga y se mide su AUC en los préstamos terminados:

| Columna eliminada | AUC | Estado |
|---|---|---|
| `last_fico_range_high` | 0,939 | SOSPECHOSA |
| `total_rec_prncp` | 0,875 | SOSPECHOSA |
| `recoveries` | 0,841 | SOSPECHOSA |
| `collection_recovery_fee` | 0,829 | SOSPECHOSA |
| `last_pymnt_amnt` | 0,820 | SOSPECHOSA |
| `total_pymnt` | 0,759 | SOSPECHOSA |
| `debt_settlement_flag` | 0,562 | ok |
| `total_rec_late_fee` | 0,555 | ok |
| `out_prncp` | 0,500 | ok (vale 0 en todos los terminados) |
| `hardship_flag` | 0,500 | ok (vale N en todos los terminados) |

La prueba detecta las fugas fuertes, pero no todas: `debt_settlement_flag` u `out_prncp` son fuga por definición y no superan el umbral. Por eso la decisión principal sobre fuga se toma por el **significado** de cada columna (punto 1.2), y el AUC sirve como red de seguridad.

Nota sobre deriva temporal: `initial_list_status` tiene AUC 0,500 en conjunto y 0,481 en test (por debajo de 0,5). La relación entre la categoría y el impago se invierte entre train y test, y la proporción de `w` pasa del 0 % en 2011 al 83 % en 2018. Conviene vigilarla en el modelo.

## 6. Salida para el plan de SparkML

Fichero: `data/loans_clean.parquet` (1.277.459 filas, 69 columnas).

| Rol | Columnas |
|---|---|
| Identificador (no feature) | `id` |
| Partición temporal (no feature) | `issue_d` (date), `issue_year` (int) |
| Etiqueta | `label` (int, 0/1) |
| Categóricas (8), texto limpio para `StringIndexer` + `OneHotEncoder` | `grade`, `sub_grade`, `home_ownership`, `verification_status`, `purpose`, `addr_state`, `application_type`, `initial_list_status` |
| Numéricas (57), double sin nulos | `loan_amnt`, `term_months`, `int_rate`, `installment`, `emp_length_years`, `emp_length_desconocida`, `annual_inc`, `dti`, `fico_score`, `credit_hist_months`, `delinq_2yrs`, `inq_last_6mths`, `open_acc`, `pub_rec`, `revol_bal`, `revol_util`, `total_acc`, `collections_12_mths_ex_med`, `acc_now_delinq`, `tot_coll_amt`, `tot_cur_bal`, `total_rev_hi_lim`, `acc_open_past_24mths`, `avg_cur_bal`, `bc_open_to_buy`, `bc_util`, `chargeoff_within_12_mths`, `delinq_amnt`, `mo_sin_old_il_acct`, `mo_sin_old_rev_tl_op`, `mo_sin_rcnt_rev_tl_op`, `mo_sin_rcnt_tl`, `mort_acc`, `mths_since_recent_bc`, `mths_since_recent_inq`, `num_accts_ever_120_pd`, `num_actv_bc_tl`, `num_actv_rev_tl`, `num_bc_sats`, `num_bc_tl`, `num_il_tl`, `num_op_rev_tl`, `num_rev_accts`, `num_rev_tl_bal_gt_0`, `num_sats`, `num_tl_120dpd_2m`, `num_tl_30dpd`, `num_tl_90g_dpd_24m`, `num_tl_op_past_12m`, `pct_tl_nvr_dlq`, `percent_bc_gt_75`, `pub_rec_bankruptcies`, `tax_liens`, `tot_hi_cred_lim`, `total_bal_ex_mort`, `total_bc_limit`, `total_il_high_credit_limit` |

Las listas también están en `resultados/columnas_finales.json` para que el script de modelado las lea directamente.

Recomendaciones para el modelado:

- `StringIndexer(handleInvalid="keep")`: alguna categoría poco frecuente puede aparecer solo en test.
- `sub_grade` contiene a `grade` (y ambas casi determinan `int_rate`): para LogisticRegression conviene usar solo una de las tres o regularizar. Para los árboles no es un problema.
- Desbalanceo 80/20: usar `weightCol` o evaluar con AUC-ROC / AUC-PR además de accuracy.
- Para LogisticRegression, `StandardScaler` y quizá `log1p` de los importes (`annual_inc`, `revol_bal`, `tot_cur_bal`...), que tienen colas muy largas.
- **Cuidado al evaluar DecisionTree con `BinaryClassificationEvaluator`**: su `rawPrediction` son recuentos de clase de la hoja, no probabilidades. Con la columna por defecto, un árbol de profundidad 6 dio AUC 0,536 en la prueba; con `rawPredictionCol="probability"` dio 0,679. Usar siempre `probability` para los árboles.
- Prueba de humo realizada sobre una muestra del 10 % del Parquet (train hasta 2015, test 2016-2018): Pipeline `StringIndexer(handleInvalid="keep")` + `OneHotEncoder` + `VectorAssembler` + LogisticRegression dio AUC 0,706 en test, sin errores de nulos. Es una referencia, no el resultado del trabajo.
- Las estadísticas de imputación ya se calcularon solo con train. Si se añade escalado, ajustarlo también solo con train (dentro del Pipeline).

## 7. Cómo ejecutar en Windows

Desde la carpeta `Semana 10`:

```
python 01_perfil.py  [--cores 16] [--mem 8g]
python 02_limpieza.py [--cores 16] [--mem 8g]
python 03_fuga.py    [--cores 16] [--mem 8g] [--control]
```

- Todos aceptan `--cores` (por defecto `local[*]`) y `--mem` (memoria del driver, por defecto 8g). `01` y `02` aceptan `--muestra N` para una prueba rápida con las primeras N filas.
- `spark.sql.shuffle.partitions = 16`.
- Escribir Parquet en Windows requiere `winutils.exe` y `hadoop.dll` (Hadoop 3) en `%HADOOP_HOME%\bin`. El resto de salidas (CSV/JSON de `resultados/`) se escriben con Python y no lo necesitan.
- Tiempos medidos en un contenedor Linux con solo 2 núcleos y 5 GB para el driver: `02_limpieza.py` 2,5 min, `03_fuga.py --control` 3 min. En el portátil con 16 hilos debería ir más rápido.

## Anexo A. Decisión por columna (151 columnas)

"% nulos (todas)" se mide sobre los 2.260.668 préstamos reales; "% nulos (terminadas)" sobre los 1.348.099 terminados.

| # | Columna | % nulos (todas) | % nulos (terminadas) | Decisión | Motivo |
|---|---|---|---|---|---|
| 1 | `id` | 0.00 | 0.00 | conservar (id, no feature) | identificador del préstamo; solo trazabilidad y detección de filas basura |
| 2 | `member_id` | 100.00 | 100.00 | eliminar | 100 % nulo |
| 3 | `loan_amnt` | 0.00 | 0.00 | conservar (numérica) | importe solicitado, conocido en la solicitud |
| 4 | `funded_amnt` | 0.00 | 0.00 | eliminar | redundante con loan_amnt (difiere en 0,15 % de filas) |
| 5 | `funded_amnt_inv` | 0.00 | 0.00 | eliminar | parte financiada por inversores: lado inversor, redundante |
| 6 | `term` | 0.00 | 0.00 | conservar (numérica) | texto ' 36 months' -> term_months (36/60) |
| 7 | `int_rate` | 0.00 | 0.00 | conservar (numérica) | tipo asignado por LC al conceder, antes del resultado (válido, documentado) |
| 8 | `installment` | 0.00 | 0.00 | conservar (numérica) | cuota mensual, fijada al conceder |
| 9 | `grade` | 0.00 | 0.00 | conservar (categórica) | nota de riesgo asignada por LC al conceder (válida, documentada) |
| 10 | `sub_grade` | 0.00 | 0.00 | conservar (categórica) | subnota asignada por LC al conceder (válida, documentada) |
| 11 | `emp_title` | 7.39 | 6.38 | eliminar | texto libre (>500.000 valores distintos) |
| 12 | `emp_length` | 6.50 | 5.83 | conservar (numérica) | texto '10+ years' -> emp_length_years + emp_length_desconocida |
| 13 | `home_ownership` | 0.00 | 0.00 | conservar (categórica) | situación de vivienda declarada |
| 14 | `annual_inc` | 0.00 | 0.00 | conservar (numérica) | ingresos declarados (en Joint App se usa annual_inc_joint) |
| 15 | `verification_status` | 0.00 | 0.00 | conservar (categórica) | verificación de ingresos en la solicitud |
| 16 | `issue_d` | 0.00 | 0.00 | conservar (fecha, no feature) | fecha de emisión: partición temporal, no es feature |
| 17 | `loan_status` | 0.00 | 0.00 | etiqueta | resultado del préstamo: origen de la etiqueta |
| 18 | `pymnt_plan` | 0.00 | 0.00 | eliminar: FUGA | plan de pagos posterior; además constante 'n' en terminados |
| 19 | `url` | 0.00 | 0.00 | eliminar | URL con el id |
| 20 | `desc` | 94.42 | 90.66 | eliminar | texto libre, 90 % nulo en terminados |
| 21 | `purpose` | 0.00 | 0.00 | conservar (categórica) | finalidad del préstamo |
| 22 | `title` | 1.03 | 1.24 | eliminar | texto libre (>60.000 distintos), duplica purpose |
| 23 | `zip_code` | 0.00 | 0.00 | eliminar | código postal truncado '123xx'; alta cardinalidad, addr_state lo resume |
| 24 | `addr_state` | 0.00 | 0.00 | conservar (categórica) | estado de residencia |
| 25 | `dti` | 0.08 | 0.03 | conservar (numérica) | ratio deuda/ingresos (en Joint App se usa dti_joint) |
| 26 | `delinq_2yrs` | 0.00 | 0.00 | conservar (numérica) | morosidades 30+ días en 2 años previos (buró) |
| 27 | `earliest_cr_line` | 0.00 | 0.00 | derivar y descartar | 'Mon-YYYY' -> credit_hist_months (meses de historial) |
| 28 | `fico_range_low` | 0.00 | 0.00 | derivar y descartar | -> fico_score = media del rango |
| 29 | `fico_range_high` | 0.00 | 0.00 | derivar y descartar | -> fico_score; high = low + 4 siempre (redundante) |
| 30 | `inq_last_6mths` | 0.00 | 0.00 | conservar (numérica) | consultas de crédito en 6 meses (buró) |
| 31 | `mths_since_last_delinq` | 51.25 | 50.44 | eliminar | >50 % nulos (nulo = nunca); lo cubren delinq_2yrs y pct_tl_nvr_dlq |
| 32 | `mths_since_last_record` | 84.11 | 82.98 | eliminar | 83 % nulos; lo cubre pub_rec |
| 33 | `open_acc` | 0.00 | 0.00 | conservar (numérica) | líneas de crédito abiertas (buró) |
| 34 | `pub_rec` | 0.00 | 0.00 | conservar (numérica) | registros públicos negativos (buró) |
| 35 | `revol_bal` | 0.00 | 0.00 | conservar (numérica) | saldo revolving (buró) |
| 36 | `revol_util` | 0.08 | 0.07 | conservar (numérica) | % uso revolving; se limpia '%' si aparece |
| 37 | `total_acc` | 0.00 | 0.00 | conservar (numérica) | líneas de crédito totales (buró) |
| 38 | `initial_list_status` | 0.00 | 0.00 | conservar (categórica) | mercado inicial w/f, decidido al conceder |
| 39 | `out_prncp` | 0.00 | 0.00 | eliminar: FUGA | principal pendiente: posterior a la concesión |
| 40 | `out_prncp_inv` | 0.00 | 0.00 | eliminar: FUGA | principal pendiente inversores: posterior |
| 41 | `total_pymnt` | 0.00 | 0.00 | eliminar: FUGA | total pagado: posterior |
| 42 | `total_pymnt_inv` | 0.00 | 0.00 | eliminar: FUGA | total pagado a inversores: posterior |
| 43 | `total_rec_prncp` | 0.00 | 0.00 | eliminar: FUGA | principal recibido: posterior |
| 44 | `total_rec_int` | 0.00 | 0.00 | eliminar: FUGA | intereses recibidos: posterior |
| 45 | `total_rec_late_fee` | 0.00 | 0.00 | eliminar: FUGA | recargos por retraso: posterior |
| 46 | `recoveries` | 0.00 | 0.00 | eliminar: FUGA | recobros tras el impago: solo existen si hay impago |
| 47 | `collection_recovery_fee` | 0.00 | 0.00 | eliminar: FUGA | comisión de recobro: solo si hay impago |
| 48 | `last_pymnt_d` | 0.11 | 0.17 | eliminar: FUGA | fecha del último pago: posterior |
| 49 | `last_pymnt_amnt` | 0.00 | 0.00 | eliminar: FUGA | importe del último pago: posterior |
| 50 | `next_pymnt_d` | 59.51 | 99.79 | eliminar: FUGA | próximo pago: posterior (99,8 % nulo en terminados) |
| 51 | `last_credit_pull_d` | 0.00 | 0.00 | eliminar: FUGA | última consulta de crédito de LC: posterior |
| 52 | `last_fico_range_high` | 0.00 | 0.00 | eliminar: FUGA | FICO más reciente: posterior y muy ligado al impago |
| 53 | `last_fico_range_low` | 0.00 | 0.00 | eliminar: FUGA | FICO más reciente: posterior y muy ligado al impago |
| 54 | `collections_12_mths_ex_med` | 0.01 | 0.01 | conservar (numérica) | cobros 12 meses excl. médicos (buró) |
| 55 | `mths_since_last_major_derog` | 74.31 | 73.76 | eliminar | 74 % nulos |
| 56 | `policy_code` | 0.00 | 0.00 | eliminar | constante (1.0) |
| 57 | `application_type` | 0.00 | 0.00 | conservar (categórica) | Individual / Joint App |
| 58 | `annual_inc_joint` | 94.66 | 98.09 | derivar y descartar | sustituye annual_inc en Joint App y se descarta (98 % nulo) |
| 59 | `dti_joint` | 94.66 | 98.09 | derivar y descartar | sustituye dti en Joint App y se descarta (98 % nulo) |
| 60 | `verification_status_joint` | 94.88 | 98.10 | eliminar | 98 % nulo (solo Joint App) |
| 61 | `acc_now_delinq` | 0.00 | 0.00 | conservar (numérica) | cuentas morosas ahora (buró) |
| 62 | `tot_coll_amt` | 3.11 | 5.21 | conservar (numérica) | importe total en cobro (buró) |
| 63 | `tot_cur_bal` | 3.11 | 5.21 | conservar (numérica) | saldo total actual (buró); su nulo marca préstamos 2007-2012 sin bloque de buró |
| 64 | `open_acc_6m` | 38.31 | 60.12 | eliminar | 60 % nulo: solo existe desde finales de 2015 |
| 65 | `open_act_il` | 38.31 | 60.12 | eliminar | 60 % nulo: solo desde finales de 2015 |
| 66 | `open_il_12m` | 38.31 | 60.12 | eliminar | 60 % nulo: solo desde finales de 2015 |
| 67 | `open_il_24m` | 38.31 | 60.12 | eliminar | 60 % nulo: solo desde finales de 2015 |
| 68 | `mths_since_rcnt_il` | 40.25 | 61.17 | eliminar | 61 % nulo: solo desde finales de 2015 |
| 69 | `total_bal_il` | 38.31 | 60.12 | eliminar | 60 % nulo: solo desde finales de 2015 |
| 70 | `il_util` | 47.28 | 65.50 | eliminar | 66 % nulo: solo desde finales de 2015 |
| 71 | `open_rv_12m` | 38.31 | 60.12 | eliminar | 60 % nulo: solo desde finales de 2015 |
| 72 | `open_rv_24m` | 38.31 | 60.12 | eliminar | 60 % nulo: solo desde finales de 2015 |
| 73 | `max_bal_bc` | 38.31 | 60.12 | eliminar | 60 % nulo: solo desde finales de 2015 |
| 74 | `all_util` | 38.32 | 60.12 | eliminar | 60 % nulo: solo desde finales de 2015 |
| 75 | `total_rev_hi_lim` | 3.11 | 5.21 | conservar (numérica) | límite revolving total (buró) |
| 76 | `inq_fi` | 38.31 | 60.12 | eliminar | 60 % nulo: solo desde finales de 2015 |
| 77 | `total_cu_tl` | 38.31 | 60.12 | eliminar | 60 % nulo: solo desde finales de 2015 |
| 78 | `inq_last_12m` | 38.31 | 60.12 | eliminar | 60 % nulo: solo desde finales de 2015 |
| 79 | `acc_open_past_24mths` | 2.21 | 3.71 | conservar (numérica) | cuentas abiertas en 24 meses (buró) |
| 80 | `avg_cur_bal` | 3.11 | 5.21 | conservar (numérica) | saldo medio por cuenta (buró) |
| 81 | `bc_open_to_buy` | 3.31 | 4.74 | conservar (numérica) | crédito disponible en tarjetas (buró); nulo = sin tarjeta -> 0 |
| 82 | `bc_util` | 3.36 | 4.80 | conservar (numérica) | % uso de tarjetas (buró); nulo = sin límite de tarjeta -> 0 |
| 83 | `chargeoff_within_12_mths` | 0.01 | 0.01 | conservar (numérica) | fallidos en 12 meses (buró) |
| 84 | `delinq_amnt` | 0.00 | 0.00 | conservar (numérica) | importe moroso (buró) |
| 85 | `mo_sin_old_il_acct` | 6.15 | 8.04 | conservar (numérica) | meses desde la cuenta a plazos más antigua; nulo = sin cuentas a plazos -> 0 |
| 86 | `mo_sin_old_rev_tl_op` | 3.11 | 5.21 | conservar (numérica) | meses desde la cuenta revolving más antigua (buró) |
| 87 | `mo_sin_rcnt_rev_tl_op` | 3.11 | 5.21 | conservar (numérica) | meses desde la cuenta revolving más reciente (buró) |
| 88 | `mo_sin_rcnt_tl` | 3.11 | 5.21 | conservar (numérica) | meses desde la cuenta más reciente (buró) |
| 89 | `mort_acc` | 2.21 | 3.71 | conservar (numérica) | hipotecas (buró) |
| 90 | `mths_since_recent_bc` | 3.25 | 4.67 | conservar (numérica) | meses desde la tarjeta más reciente; nulo -> mediana de train |
| 91 | `mths_since_recent_bc_dlq` | 77.01 | 76.33 | eliminar | 76 % nulos |
| 92 | `mths_since_recent_inq` | 13.07 | 13.12 | conservar (numérica) | meses desde la última consulta; nulo = ninguna en 24 meses -> 25 |
| 93 | `mths_since_recent_revol_delinq` | 67.25 | 66.62 | eliminar | 67 % nulos |
| 94 | `num_accts_ever_120_pd` | 3.11 | 5.21 | conservar (numérica) | cuentas alguna vez 120+ días de retraso (buró) |
| 95 | `num_actv_bc_tl` | 3.11 | 5.21 | conservar (numérica) | tarjetas activas (buró) |
| 96 | `num_actv_rev_tl` | 3.11 | 5.21 | conservar (numérica) | revolving activas (buró) |
| 97 | `num_bc_sats` | 2.59 | 4.35 | conservar (numérica) | tarjetas al corriente (buró) |
| 98 | `num_bc_tl` | 3.11 | 5.21 | conservar (numérica) | tarjetas totales (buró) |
| 99 | `num_il_tl` | 3.11 | 5.21 | conservar (numérica) | cuentas a plazos (buró) |
| 100 | `num_op_rev_tl` | 3.11 | 5.21 | conservar (numérica) | revolving abiertas (buró) |
| 101 | `num_rev_accts` | 3.11 | 5.21 | conservar (numérica) | cuentas revolving (buró) |
| 102 | `num_rev_tl_bal_gt_0` | 3.11 | 5.21 | conservar (numérica) | revolving con saldo (buró) |
| 103 | `num_sats` | 2.59 | 4.35 | conservar (numérica) | cuentas al corriente (buró) |
| 104 | `num_tl_120dpd_2m` | 6.80 | 8.91 | conservar (numérica) | cuentas 120+ días en 2 meses (buró); nulo -> 0 (moda, 99,9 %) |
| 105 | `num_tl_30dpd` | 3.11 | 5.21 | conservar (numérica) | cuentas 30 días de retraso (buró) |
| 106 | `num_tl_90g_dpd_24m` | 3.11 | 5.21 | conservar (numérica) | cuentas 90+ días en 24 meses (buró) |
| 107 | `num_tl_op_past_12m` | 3.11 | 5.21 | conservar (numérica) | cuentas abiertas en 12 meses (buró) |
| 108 | `pct_tl_nvr_dlq` | 3.12 | 5.22 | conservar (numérica) | % cuentas nunca morosas (buró) |
| 109 | `percent_bc_gt_75` | 3.33 | 4.77 | conservar (numérica) | % tarjetas por encima del 75 % de uso; nulo = sin tarjeta -> 0 |
| 110 | `pub_rec_bankruptcies` | 0.06 | 0.10 | conservar (numérica) | quiebras (buró) |
| 111 | `tax_liens` | 0.00 | 0.01 | conservar (numérica) | embargos fiscales (buró) |
| 112 | `tot_hi_cred_lim` | 3.11 | 5.21 | conservar (numérica) | límite total de crédito (buró) |
| 113 | `total_bal_ex_mort` | 2.21 | 3.71 | conservar (numérica) | saldo total sin hipoteca (buró) |
| 114 | `total_bc_limit` | 2.21 | 3.71 | conservar (numérica) | límite total de tarjetas (buró) |
| 115 | `total_il_high_credit_limit` | 3.11 | 5.21 | conservar (numérica) | límite total a plazos (buró) |
| 116 | `revol_bal_joint` | 95.22 | 98.62 | eliminar | co-solicitante: 98,6 % nulo |
| 117 | `sec_app_fico_range_low` | 95.22 | 98.62 | eliminar | co-solicitante: 98,6 % nulo |
| 118 | `sec_app_fico_range_high` | 95.22 | 98.62 | eliminar | co-solicitante: 98,6 % nulo |
| 119 | `sec_app_earliest_cr_line` | 95.22 | 98.62 | eliminar | co-solicitante: 98,6 % nulo |
| 120 | `sec_app_inq_last_6mths` | 95.22 | 98.62 | eliminar | co-solicitante: 98,6 % nulo |
| 121 | `sec_app_mort_acc` | 95.22 | 98.62 | eliminar | co-solicitante: 98,6 % nulo |
| 122 | `sec_app_open_acc` | 95.22 | 98.62 | eliminar | co-solicitante: 98,6 % nulo |
| 123 | `sec_app_revol_util` | 95.30 | 98.64 | eliminar | co-solicitante: 98,6 % nulo |
| 124 | `sec_app_open_act_il` | 95.22 | 98.62 | eliminar | co-solicitante: 98,6 % nulo |
| 125 | `sec_app_num_rev_accts` | 95.22 | 98.62 | eliminar | co-solicitante: 98,6 % nulo |
| 126 | `sec_app_chargeoff_within_12_mths` | 95.22 | 98.62 | eliminar | co-solicitante: 98,6 % nulo |
| 127 | `sec_app_collections_12_mths_ex_med` | 95.22 | 98.62 | eliminar | co-solicitante: 98,6 % nulo |
| 128 | `sec_app_mths_since_last_major_derog` | 98.41 | 99.51 | eliminar | co-solicitante: 99,5 % nulo |
| 129 | `hardship_flag` | 0.00 | 0.00 | eliminar: FUGA | dificultades de pago: posterior a la concesión |
| 130 | `hardship_type` | 99.52 | 99.57 | eliminar: FUGA | programa de dificultades: posterior |
| 131 | `hardship_reason` | 99.52 | 99.57 | eliminar: FUGA | programa de dificultades: posterior |
| 132 | `hardship_status` | 99.52 | 99.57 | eliminar: FUGA | programa de dificultades: posterior |
| 133 | `deferral_term` | 99.52 | 99.57 | eliminar: FUGA | programa de dificultades: posterior |
| 134 | `hardship_amount` | 99.52 | 99.57 | eliminar: FUGA | programa de dificultades: posterior |
| 135 | `hardship_start_date` | 99.52 | 99.57 | eliminar: FUGA | programa de dificultades: posterior |
| 136 | `hardship_end_date` | 99.52 | 99.57 | eliminar: FUGA | programa de dificultades: posterior |
| 137 | `payment_plan_start_date` | 99.52 | 99.57 | eliminar: FUGA | programa de dificultades: posterior |
| 138 | `hardship_length` | 99.52 | 99.57 | eliminar: FUGA | programa de dificultades: posterior |
| 139 | `hardship_dpd` | 99.52 | 99.57 | eliminar: FUGA | programa de dificultades: posterior |
| 140 | `hardship_loan_status` | 99.52 | 99.57 | eliminar: FUGA | programa de dificultades: posterior |
| 141 | `orig_projected_additional_accrued_interest` | 99.62 | 99.72 | eliminar: FUGA | programa de dificultades: posterior |
| 142 | `hardship_payoff_balance_amount` | 99.52 | 99.57 | eliminar: FUGA | programa de dificultades: posterior |
| 143 | `hardship_last_payment_amount` | 99.52 | 99.57 | eliminar: FUGA | programa de dificultades: posterior |
| 144 | `disbursement_method` | 0.00 | 0.00 | eliminar | DirectPay solo existe desde 2016: valor nunca visto en train (<=2015) |
| 145 | `debt_settlement_flag` | 0.00 | 0.00 | eliminar: FUGA | acuerdo de deuda tras el impago |
| 146 | `debt_settlement_flag_date` | 98.49 | 97.53 | eliminar: FUGA | acuerdo de deuda tras el impago |
| 147 | `settlement_status` | 98.49 | 97.53 | eliminar: FUGA | acuerdo de deuda tras el impago |
| 148 | `settlement_date` | 98.49 | 97.53 | eliminar: FUGA | acuerdo de deuda tras el impago |
| 149 | `settlement_amount` | 98.49 | 97.53 | eliminar: FUGA | acuerdo de deuda tras el impago |
| 150 | `settlement_percentage` | 98.49 | 97.53 | eliminar: FUGA | acuerdo de deuda tras el impago |
| 151 | `settlement_term` | 98.49 | 97.53 | eliminar: FUGA | acuerdo de deuda tras el impago |
