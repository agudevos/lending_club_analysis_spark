# Análisis del uso de IA en el trabajo de Big Data

## Resumen

La IA se ha usado en todo el ciclo del trabajo final de la semana 10 (Spark sobre el dataset Lending Club) como herramienta de apoyo para los siguientes puntos: elección del dataset, comprensión del problema, perfilado de los datos, diseño del modelado, escritura y revisión del código, diagnóstico de problemas del entorno, interpretación de resultados y diseño del experimento de escalabilidad. Se trabajó con Claude Opus en modo agente, con acceso a la carpeta del alumno y a un contenedor en la nube de 2 cores y 7 GB, y con subagentes lanzados por Claude para tareas concretas. Este análisis cubre la sessión en la que se desarrollaron todas estas fases.

El papel del alumno fue realizar la base del proyecto, decidir y ejecutar. Las ejecuciones largas se hicieron en su portátil Windows (Ryzen 7 5700U, 15 GB, Spark 4.2.1), porque la IA no podía reproducirlas. El alumno pidió más opciones de dataset, objetó el tamaño de la partición temporal, preguntó qué garantizaba que la limpieza fuese correcta, pidió revisores independientes en varias ocasiones e insistió en corregir el problema de censura de la etiqueta aunque ya existiera un experimento que lo mitigaba parcialmente.

La organización fue la siguiente. Claude actuó como coordinador y repartió el trabajo entre subagentes especializados (análisis de datos, notebook, scripts, informe, validación con DuckDB y revisores de solo lectura). Para la versión 2 se usó una especificación común y un contrato de ficheros de resultados. Antes de cada ejecución larga se validó con una muestra del 5 % en el contenedor y se hizo una revisión cruzada.

El balance es mixto y conviene leerlo así. La IA aportó velocidad, un perfilado de datos que el alumno no habría podido hacer a mano en el tiempo disponible y varias correcciones de fondo. También cometió errores propios de diseño, de recursos y de redacción, y buena parte de ellos los encontraron los datos, los revisores o el propio alumno. Se hicieron cuatro ejecuciones completas del análisis: la primera con rejillas pequeñas (64 minutos), una segunda con rejillas ampliadas que falló por falta de memoria, una tercera con rejillas intermedias (83 minutos, la versión 1 definitiva) y la final de la versión 2 (86 minutos). El experimento de escalabilidad (144 mediciones) duró 1 h 50 min.

## Fase 1. Selección del dataset

### En qué ha ayudado la IA

- Propuso inicialmente cuatro opciones (Chicago Crimes, HIGGS, NYC Taxi y un trabajo solo con DataFrames) y, tras pedirle el alumno más alternativas incluyendo opciones más cercanas a sus gustos personales, elaboró una tabla de nueve datasets (US Accidents, retrasos de vuelos, NYC Taxi, HIGGS, SUSY, Lending Club, Chicago Crimes, Covertype y Amazon Reviews) con tamaño, problema, ventajas e inconvenientes.
- Ante la pregunta del alumno, sobre si Lending Club cumplía los requisitos para el proyecto, buscó datos en la web (2,3 M de préstamos concedidos, 151 columnas, 1,6 GB, y 27,6 M de rechazados) y documentó la viabilidad.
- Anticipó trampas antes de comprometerse con el dataset: fuga de información por columnas posteriores a la concesión, definición de la etiqueta al excluir los préstamos Current, formatos sucios, desbalanceo (en torno al 20 % de impago), variables categóricas y descarga desde Kaggle.
- A petición del alumno describió las fases generales del trabajo (problema, datos, limpieza, EDA, SparkML, rendimiento y entregables).

### Errores que la IA ha detectado

- La fuga de información y el problema de la etiqueta se identificaron como riesgos desde la fase de selección, antes de ver los datos. Después se confirmaron con ellos (fase 2).

### Errores que ha cometido la IA

- Recomendó en primer lugar Chicago Crimes por comodidad (ya estaba descargado), aunque repetía el dataset de la semana 8 y el enunciado valora las fuentes nuevas. El alumno lo corrigió al pedir más opciones.
- Formuló de forma ambigua que el informe PDF "incluía" los scripts. El alumno aclaró que no es necesario.

### Prompt que habría servido para iniciar la fase

```
Contexto: trabajo final de la semana 10 de la asignatura Integración, Gestión y Procesamiento de Datos a Gran Escala (máster). Hay que usar Spark, solo con DataFrames o también con SparkML. El enunciado valora más usar fuentes externas (UCI, Kaggle) y, sobre todo, datasets grandes. Se entrega código, un informe PDF (descripción, por qué, fuentes, implementación, resultados y conclusiones) y un vídeo de 5 minutos. En la semana 8 usé Chicago Crimes y en la 9 el dataset breast cancer en formato LIBSVM. Ejecutaré todo en mi portátil Windows (Ryzen 7 de 8 núcleos, 15 GB de RAM, Spark 4.2.1 en local). Tú trabajas en un contenedor de 2 cores y 7 GB, así que no podrás ejecutar nada a escala completa.

Objetivo: elegir el dataset del trabajo. Quiero decidir yo, así que necesito criterios y una comparación honesta, no solo una recomendación.

Restricciones: debe ser una fuente externa y distinta de las que ya he usado, suficientemente grande para que Spark tenga sentido, y viable en mi portátil. Debe permitir un problema de predicción claro y mucho trabajo con DataFrames.

Entregable: una tabla de 6 a 8 candidatos con tamaño, tipo de problema, fuente, ventajas e inconvenientes, y dos finalistas con una recomendación razonada.

Verificación: comprueba en la web los tamaños y la disponibilidad de descarga en lugar de darlos de memoria, e indica la fuente. Para cada finalista enumera los riesgos que se pueden anticipar antes de ver los datos (fuga de información, definición de la etiqueta, desbalanceo, formatos, formatos de fichero no divisibles) y qué comprobarías sobre los datos antes de comprometernos con él. No elijas por comodidad ni por lo que ya esté descargado.
```

## Fase 2. Comprensión del problema y análisis de los datos

### En qué ha ayudado la IA

- Explicó la pregunta de negocio, el papel de cada fichero (préstamos concedidos con resultado y rechazados sin resultado, usados solo para análisis) y por qué no conviene leer el .gz (no es divisible y usa un solo core).
- Comparó PySpark con pandas para la limpieza (pandas cargaría 1,7 GB en un solo core) y propuso un plan de validación de la limpieza: perfil previo, comprobación de que ningún cast falla en silencio, cuadre de recuentos, rangos de negocio, sanidad de la etiqueta, prueba de fuga con AUC por variable y un criterio de "suficiente".
- Al observar la cabecera real de los rechazados (9 columnas, otros nombres y formatos) propuso limpiar ambos datasets por separado y unirlos solo en las columnas comunes. Añadió el sesgo de selección (reject inference) como limitación.
- A petición del alumno lanzó un subagente que analizó en profundidad el dataset de aprobados con DuckDB y PySpark sobre el CSV completo. Describió el plan de SparkML (StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler, Pipeline, pesos de clase, cuatro modelos, AUC como métrica y comparación con la nota sub\_grade de Lending Club).

### Errores que la IA ha detectado

El subagente de análisis encontró, con datos reales:

- 33 filas basura repartidas por el fichero y 1.348.099 préstamos terminados.
- 38 columnas con fuga de información y 43 eliminadas por otros motivos.
- 70.276 préstamos de 2007 a 2012 sin datos de buró.
- Los valores dti=999, dti>100 e ingresos 0 correspondían todos a solicitudes conjuntas, por lo que había que usar dti\_joint y annual\_inc\_joint.
- Spark 4 tiene ANSI activado y un cast fallido lanza una excepción, por lo que hay que usar try\_cast.
- El AUC del árbol de decisión calculado con rawPrediction es incorrecto (0,536 frente a 0,679 con probability).
- Censura temporal: solo había terminado el 67,5 % de los préstamos de 2016, el 38,2 % de 2017 y el 11,4 % de 2018.
- Escribir Parquet en Windows requiere winutils.

Además, al abrir los datos Claude detectó un error propio, descrito abajo (la regex de Employment Length).

### Errores que ha cometido la IA

- Los fragmentos de limpieza que dio al principio eran hipótesis escritas sin mirar los datos. Claude lo admitió cuando el alumno preguntó qué aseguraba que la limpieza fuese correcta.
- Supuso formatos que los datos desmintieron: int\_rate con "%" y emp\_length con "n/a". En esta versión de Kaggle int\_rate y revol\_util ya son numéricos y emp\_length no tiene "n/a". Su regex de "< 1 year" lo habría convertido en 1. Se detectó al mirar la cabecera y el perfil reales.
- Se atribuyó al enunciado una partición temporal que no exigía. Lo afirmó el subagente de análisis en su informe y en realidad era una propuesta de Claude. La IA principal lo corrigió al resumírselo al alumno, sin que nadie más interviniera.

### Prompt que habría servido para iniciar la fase

```
Contexto: he elegido Lending Club (Kaggle) para el trabajo final de Spark. Tengo descargados el fichero de préstamos concedidos (unos 2,3 M de filas, 151 columnas, 1,6 GB) y el de rechazados (unos 27,6 M de filas). Los rechazados no tienen resultado y los concedidos sí. Voy a ejecutar en mi portátil Windows con Spark 4.2.1 y 15 GB. Todavía no he limpiado nada.

Objetivo: entender el problema y el estado real de los datos antes de escribir ninguna regla de limpieza ni ningún modelo. Quiero poder explicar qué se va a predecir y por qué.

Restricciones: no escribas código de limpieza a partir de suposiciones sobre formatos. Primero perfila los ficheros reales (cabeceras, tipos, nulos, rangos, valores raros, formatos de fecha y de porcentaje) con una herramienta que pueda leer el CSV completo sin cargarlo entero en memoria. Tampoco leas el .gz directamente para cómputo pesado. Ten en cuenta que Spark 4 puede lanzar excepciones en casts fallidos.

Entregable: (1) una explicación breve de la pregunta de negocio y del papel de cada fichero. (2) Un informe de perfilado con los hallazgos que afecten a la limpieza: filas corruptas, columnas con fuga de información (posteriores a la concesión), columnas casi vacías, valores imposibles y su causa, distribución temporal y estado de los préstamos por año de concesión. (3) Un plan de validación con criterios de "limpieza correcta y suficiente" que pueda comprobar con cifras, incluida una prueba de fuga.

Verificación: cada afirmación sobre un formato o un valor debe ir con la evidencia (recuento o ejemplo). Separa lo que has comprobado en los datos de lo que supones. Si algo que yo o tú dimos por hecho no se cumple, dilo explícitamente. No me atribuyas requisitos del enunciado que no estén en él.
```

## Fase 3. Planificación y decisiones de diseño

### En qué ha ayudado la IA

- El subagente propuso una partición temporal (entrenamiento 2012-2014 y test 2015 con préstamos a 36 meses) para evitar la censura. Cuando el alumno objetó que quedaba pequeña (unas 660.000 filas), Claude propuso una partición aleatoria 80/20 sobre todo el dataset limpio como experimento principal y la temporal como prueba de robustez.
- Claude mejoró el script 04\_modelos.py proporcionado por el alumno con la referencia sub\_grade, el experimento A (con y sin pesos), el B (con TrainValidationSplit) y el C (temporal). Revisó los fallos de código y mejoras de diseño posibles y lo probó con una muestra del 5 %.
- Un subagente creó un notebook completo en base al script aportado y lo validó con la misma muestra del 5 %.

### Errores que la IA ha detectado

- Al probar 04\_modelos.py con la muestra, Claude detectó un fallo. Aparecía un KeyError porque StandardScaler pierde los metadatos con los nombres de las variables.
- El subagente del notebook no pudo obtener datos reales de rechazados y lo dijo explícitamente, indicando que esa sección se había validado solo con datos sintéticos.

### Errores que ha cometido la IA

- Diseño con un fallo de fondo. Con la partición aleatoria, la censura seguía dentro de los experimentos A y B. Los préstamos de 2016 a 2018 solo estaban representados si habían terminado pronto, de modo que la etiqueta no significaba lo mismo en todos los años. Claude no lo vio al diseñar. Lo detectó una auditoría posterior (fase 6).

### Prompt que habría servido para iniciar la fase

```
Contexto: trabajo final de Spark con Lending Club. Del perfilado sabemos que hay 33 filas corruptas, unas 38 columnas con fuga de información, solicitudes conjuntas con dti e ingresos anómalos, préstamos de 2007 a 2012 sin datos de buró y mucha censura temporal (solo ha terminado el 67,5 % de los de 2016, el 38,2 % de los de 2017 y el 11,4 % de los de 2018). Spark 4 tiene ANSI activado y el AUC de un árbol de decisión con rawPrediction sale mal calculado. Ejecuto en un portátil Windows con 15 GB y Spark 4.2.1.

Objetivo: diseñar el plan de modelado antes de escribir código. El modelo predice el impago de préstamos concedidos. Hay que comparar varios modelos de SparkML con una referencia sencilla, por ejemplo la nota sub_grade de Lending Club.

Restricciones: el diseño debe decidir explícitamente (1) qué significa la etiqueta de impago en cada año de concesión y qué préstamos entran, (2) cómo se parte el dataset y por qué, teniendo en cuenta que una partición temporal estricta deja pocas filas (unas 660.000), (3) que los hiperparámetros se elijan solo con validación y que el test se toque una vez, (4) cómo se tratan las variables categóricas, la imputación (sin usar datos del test) y el desbalanceo. No me atribuyas requisitos del enunciado que no consten en él y marca como propuesta tuya lo que sea una propuesta.

Entregable: un documento de diseño corto con las decisiones, las alternativas descartadas y sus riesgos. Después, el script de modelado y un notebook que lo reproduzca, probados con una muestra del 5 %.

Verificación: para cada experimento, indica con cifras qué préstamos contiene por año y si la etiqueta es comparable entre años. Lista los puntos en los que el diseño podría dar una estimación optimista y cómo lo comprobaríamos. Di qué partes solo has probado con muestra o con datos sintéticos.
```

## Fase 4. Preparación del entorno

### En qué ha ayudado la IA

- Indicó qué instalar en el entorno virtual (ipykernel, numpy, matplotlib y pandas).
- Diagnosticó el error al importar pyspark en el entorno virtual. El PYTHONPATH apuntaba a spark/python pero no al zip de py4j, y propuso instalar py4j con la versión del zip.
- Explicó cómo elegir el kernel correcto en VS Code, identificándolo por la ruta y verificándolo con sys.executable.

### Errores que la IA ha detectado

- La causa de la importación fallida de pyspark (falta de py4j en el PYTHONPATH), a partir del mensaje de error que el alumno aportó.

### Errores que ha cometido la IA

- El registro no recoge errores de la IA en esta fase. La IA solo podía orientar a distancia, porque el entorno del alumno (Windows y una VM Linux de 3 GB) era distinto del suyo, y el diagnóstico dependió de los mensajes de error que él aportaba.

### Prompt que habría servido para iniciar la fase

```
Contexto: voy a ejecutar un trabajo de Spark con PySpark en mi portátil Windows (Ryzen 7 de 8 núcleos y 16 hilos, 15 GB de RAM) usando VS Code y notebooks. Tengo Spark 4.2.1 descomprimido en local y un entorno virtual de Python. En clase la instalación de Spark se hizo apuntando el PYTHONPATH a la carpeta spark/python. Tu entorno es distinto del mío (contenedor de 2 cores y 7 GB), así que no puedes verificar mi máquina directamente.

Objetivo: dejar el entorno listo para ejecutar scripts y un notebook de PySpark con el dataset completo, con comprobaciones que yo pueda ejecutar y pegarte.

Restricciones: indica la lista mínima de paquetes del entorno virtual y todo lo que PySpark necesita de forma indirecta (por ejemplo py4j y la versión que corresponde a mi Spark). Ten en cuenta Windows, por ejemplo winutils para escribir Parquet. Dame la memoria de la JVM recomendada para 15 GB y el número de núcleos.

Entregable: una lista corta de pasos y un script de comprobación que imprima sys.executable, las versiones de Python, PySpark y py4j, que cree una SparkSession, ejecute una operación sencilla, escriba y lea un Parquet temporal y muestre los recursos que Spark está usando.

Verificación: cuando algo falle, te pegaré el error completo y quiero que identifiques la causa antes de proponer una solución. Indica en cada paso qué salida debería ver si va bien. Dime cómo confirmar en VS Code que el kernel seleccionado es el del entorno virtual.
```

## Fase 5. Implementación y primera ejecución completa

### En qué ha ayudado la IA

- Reviso la versión inicial y mantuvo, en base a las mejoras pedidas por el alumno, los scripts y el notebook, y estimó la duración restante de la ejecución a partir de los resultados intermedios cuando el alumno lo pidió.
- La ejecución 1 (rejillas pequeñas) duró 64 minutos. Limpió 1.277.459 filas con un 20,21 % de impago. En el experimento B el AUC fue 0,690 para la referencia sub\_grade, 0,724 para regresión logística, 0,705 para árbol de decisión, 0,719 para Random Forest y 0,730 para GBT. En el C (2012-2014 para entrenar y 2015 para test, a 36 meses), GBT obtuvo 0,703. Tras ampliar las rejillas y resolver el fallo de memoria, la ejecución 3 (rejillas intermedias, la versión 1 definitiva) duró 83 minutos y dio en B 0,690 para la referencia, 0,724 para regresión logística, 0,706 para árbol, 0,719 para Random Forest y 0,732 para GBT, y 0,706 para GBT en C. Ampliar la rejilla solo mejoró GBT en 0,002.
- Un subagente revisó esa ejecución. Los datos eran correctos, pero encontró problemas en el notebook y en la interpretación.
- Cuando el alumno preguntó por la configuración de la sección de ajustes de hiperparametros, generó un analisis del coste (tiempo y memoria) frente al beneficio (probar que el óptimo no está fuera) de mantener rejillas de hiperparámetros amplias o estrecharlas.

### Errores que la IA ha detectado

La revisión de la primera ejecución, hecha por un subagente, encontró:

- Una celda con execution\_count vacío.
- Conclusiones falsas: "LR la más estable" y "regresión logística regularizada", cuando el modelo había elegido regParam=0.
- Hiperparámetros en el borde de la rejilla en los cuatro modelos.
- Coeficientes de la regresión logística con signos incoherentes.
- Un experimento C con sesgos y una importancia inflada de addr\_state.
- Errores en las gráficas de rechazados (eje mal rotulado y etiquetas solapadas) y una lectura exagerada de esa sección.

Tras una de las ejecuciones, una nueva revisión detectó también la pérdida de una corrección (ver abajo).

### Errores que ha cometido la IA

- Fallo de memoria. Tras ampliar las rejillas sin ejecutar, la segunda ejecución falló con OutOfMemoryError. TrainValidationSplit con parallelism=2 entrenaba dos Random Forest de 200 árboles a la vez con 10 GB. La IA no anticipó el consumo de memoria. Se resolvió con parallelism=1 en RF y GBT y un máximo de 150 árboles, y después, a petición del alumno, con rejillas intermedias.
- Conflicto de ficheros. Una corrección de Claude se perdió porque el alumno tenía el fichero abierto y guardó su versión. Se detectó en una revisión posterior. Desde entonces se hacen copias de seguridad, se comprueba el md5 y se mira si el alumno ha editado un fichero antes de sobrescribirlo.
- Frases del notebook que no correspondían a los resultados (las conclusiones sobre estabilidad y regularización citadas arriba). Las detectó el revisor.
- Rejillas en el borde del espacio de búsqueda, lo que impide afirmar que se hubiera alcanzado el óptimo. Se amplió la rejilla, con el error metodológico que se describe en la fase 6.

### Prompt que habría servido para iniciar la fase

```
Contexto: trabajo final de Spark con Lending Club. El diseño de modelado está acordado (referencia sub_grade y modelos de SparkML: regresión logística, árbol de decisión, Random Forest y GBT, con AUC como métrica). Voy a ejecutar en mi portátil Windows (Ryzen 7 de 8 núcleos y 16 hilos, 15 GB de RAM, unos 10 GB para la JVM de Spark 4.2.1). Tú no puedes ejecutar a escala completa, así que solo pruebas con una muestra del 5 % en un contenedor de 2 cores y 7 GB.

Objetivo: implementar la limpieza, los experimentos y el notebook de forma que la ejecución completa pueda salir bien a la primera y los textos sigan lo que dicen los resultados.

Restricciones: antes de cada ejecución larga calcula el consumo de memoria del peor caso (número de árboles, profundidad y paralelismo de TrainValidationSplit o CrossValidator) y ajusta la rejilla. Usa parallelism=1 para modelos pesados salvo que lo justifiques con cifras. Evita recalcular predicciones y libera los DataFrames persistidos. No sobrescribas ficheros que yo pueda haber editado. Antes de cambiar uno, compara su md5 con el que guardaste y haz una copia de seguridad.

Entregable: scripts numerados, un notebook que los reproduzca, ficheros de resultados que el notebook lea (no cifras escritas a mano en el texto) y un registro de tiempos por paso.

Verificación: una vez ejecutado, un revisor independiente de solo lectura comprueba que cada afirmación de los textos está respaldada por las cifras, que ningún hiperparámetro elegido está en el borde de la rejilla sin justificarlo y que los coeficientes, si se interpretan, son identificables. Dime explícitamente qué has probado solo con muestra.
```

## Fase 6. Análisis y mejora de resultados (etiqueta a 24 meses y versión 2)

### En qué ha ayudado la IA

- Tras la ejecución 3, que es la versión 1 definitiva (v1), el alumno pidió tres subagentes de solo lectura: análisis de resultados, revisión del informe y auditoría del notebook. Ninguno de los hallazgos invalidaba los resultados, pero señalaron los problemas que se detallan abajo. La revisión del informe encontró erratas, la cifra 912.602 que incluía filas basura (la correcta era 912.569) y referencias erróneas a figuras.
- Ante la pregunta del alumno sobre cómo arreglar la censura sin quedarse con pocas filas, Claude midió con DuckDB y propuso una etiqueta de impago a horizonte fijo (24 meses), por analogía con la probabilidad de impago a 12 meses de Basilea.
- Un subagente validó la etiqueta. Fijó un corte en marzo de 2019 y un margen de 4 meses (sin él, préstamos en mora aún no cancelados contaban como pagados). Detectó que last\_pymnt\_d no es fiable en impagos con acuerdo de deuda y definió el mes de impago como el mínimo entre el último pago y las cuotas pagadas estimadas, lo que corrige 4.562 etiquetas. La tasa de impago resultó del 12,77 %. Midió también el sesgo de censura: entre los préstamos terminados la tasa sube 7,7 puntos de 2013 a 2016, frente a 3,3 puntos con la etiqueta a 24 meses.
- Implementó la versión 2 (v2) con subagentes coordinados por una especificación común y un contrato de ficheros: etiqueta a 24 meses, Imputer dentro del Pipeline, regresión logística sin grade y regularizada, rejillas justificadas solo con el AUC de validación, experimento C con selección de hiperparámetros entrenando con 2012-2014 y validando con 2015, y modelo final reentrenado con 2012-2015 y evaluado una sola vez en el test de 2016, prueba de fuga con la misma partición que B y caché de predicciones.
- La ejecución final de v2 (86 minutos) coincidió exactamente con DuckDB (1.215.056 filas y 12,77 % de impago). En B el AUC fue 0,677 para la referencia, 0,706 para regresión logística, 0,688 para árbol de decisión, 0,700 para Random Forest y 0,710 para GBT. En C fue 0,686 para la referencia y 0,712 para GBT.
- Respondió preguntas de criterio del alumno. El error típico del AUC con 1,2 M de filas es del orden de ±0,002, por lo que 80/20 y 70/30 serían válidos. Para mejorar el proyecto faltaban escalabilidad, cerrar los fallos metodológicos y pulir el informe. Comprobó en los apuntes que la fórmula de Hanley y McNeil no se había visto en clase (no aparecía ni el AUC) y propuso mantenerla con una explicación.

### Errores que la IA ha detectado

La auditoría de v1 detectó los siguientes problemas, casi todos de diseño de la propia IA:

- Censura dentro de los experimentos A y B. Es el hallazgo más importante.
- El test se había usado para decidir las rejillas. El paso "0,7049 a 0,7056" que justificó ampliar la rejilla del árbol eran AUC de test. En validación empataban en 0,7054.
- Coeficientes de la regresión logística no identificables, por tres causas. OneHotEncoder con handleInvalid="keep" conservaba todas las categorías (trampa de las variables ficticias), grade estaba anidada en sub\_grade y no había regularización.
- Un experimento C optimista. Los hiperparámetros se habían elegido en B (que incluía 2015), el entrenamiento incluía préstamos a 60 meses sin terminar y la mediana se imputaba con años del test (fuga leve).
- Errores técnicos. Había un DataFrame persistido que nunca se liberaba, predicciones recalculadas cuatro veces, un assert circular con un JSON que el propio notebook sobrescribía, un eje Y truncado que exageraba las diferencias y cifras en el markdown que el código no calculaba.
- Frases falsas. "Los árboles ganan sobre todo profundidad", "con pesos el AUC apenas cambia" y "aprobación entre el 10 y el 15 %".

La revisión final de v2 detectó otros errores:

- La conclusión decía que el modelo "se degrada" en 2016, cuando el AUC sube en todos los modelos, también en la referencia.
- La explicación del AUC 0,5 del árbol sin pesos era incorrecta. En realidad Spark poda hojas hermanas con igual predicción y queda un solo nodo, lo que se confirmó en el código fuente de Spark.
- Constantes de 2016 copiadas a mano que no coincidían con los datos.
- "Coeficientes estables" con una regularización L2 casi nula.
- Con datos reales, una frase del informe decía que el AUC "cambia" cuando sube y una función elegía como "más estable" el modelo que más sube.

### Errores que ha cometido la IA

- Diseño con censura (fase 3). Con la partición aleatoria, la etiqueta de los préstamos de 2016 a 2018 no significaba lo mismo que la de los antiguos. No lo detectó al diseñar y sí lo hizo la auditoría. La corrección fue la etiqueta a 24 meses, y el alumno insistió en hacerla aunque existiera el experimento C.
- Metodología con el test. La IA tomó decisiones de rejilla con AUC de test, lo que es un error de procedimiento. Tras la petición del alumno, la versión 2 las justificó solo con validación.
- Regresión logística mal especificada. Coeficientes no identificables por las dummies completas, grade anidada en sub\_grade y sin regularización. En v2 se eliminó grade y se regularizó.
- Una predicción sobre el resultado de su propia propuesta. Dijo que la etiqueta a 24 meses daría "más filas que ahora". Con el margen de maduración necesario fueron un 5 % menos (1.215.056 frente a 1.277.459), y lo corrigió.
- Textos que contradecían los datos, tanto en v1 como en v2. Los revisores los encontraron, pero la IA los había redactado. Algunos eran explicaciones no comprobadas, como la del AUC 0,5 del árbol.

### Prompt que habría servido para iniciar la fase

```
Contexto: tengo una primera versión completa del trabajo de Spark con Lending Club. La etiqueta es impago frente a pagado entre los préstamos terminados (la ejecución limpió 1.277.459 filas con un 20,21 % de impago). La partición es aleatoria 80/20 y hay un experimento temporal adicional. El AUC en test fue 0,690 para la referencia sub_grade y 0,732 para el mejor modelo (GBT). Recuerda que el perfilado mostró que solo ha terminado el 67,5 % de los préstamos de 2016, el 38,2 % de los de 2017 y el 11,4 % de los de 2018.

Objetivo: auditar a fondo esta versión y, si hace falta, planificar una versión 2 que cierre los fallos metodológicos antes de entregar.

Restricciones: lanza al menos tres revisores independientes de solo lectura (resultados, informe y notebook) y que no vean las conclusiones de los demás. Revisa explícitamente (1) si la etiqueta significa lo mismo en todos los años, (2) si el test se ha usado para tomar alguna decisión (rejillas, selección de modelo, imputación), (3) si los coeficientes que interpretamos son identificables, (4) si cada frase y cada cifra del texto sale de los resultados, (5) errores técnicos como DataFrames sin liberar, cálculos repetidos o asserts que no comprueban nada.

Entregable: una lista priorizada de hallazgos con evidencia (cifra y fichero) y su efecto sobre las conclusiones. Si la etiqueta es problemática, una propuesta alternativa medida con una herramienta independiente (por ejemplo DuckDB) sobre el CSV completo, con el número de filas y la tasa de impago que resultarían. Una especificación común y un contrato de ficheros de resultados antes de repartir el trabajo entre subagentes.

Verificación: las cifras de la nueva etiqueta deben coincidir exactamente entre la herramienta independiente y la ejecución de Spark. No des por hecha ninguna estimación tuya (por ejemplo, el número de filas) sin medirla. Valida con una muestra y haz revisión cruzada antes de la ejecución larga. Si algo no se ha podido probar a escala completa, dilo.
```

## Fase 7. Experimento de escalabilidad

### En qué ha ayudado la IA

- El alumno proporcionó una primera versión del script 05\_escalabilidad.py, un subagente lo reviso, sugirió mejoras y generó un segundo script (06) para medir el speedup de 1 a 16 hilos, con procesos de Spark nuevos, tres repeticiones, calentamiento y reanudación. Incluía cuatro experimentos: E1 limpieza, E2 consulta sobre CSV, .gz, Parquet y rechazados, E3 modelos y E4 volumen. El subagente se cortó por un límite de uso y se reanudó.
- El alumno ejecutó el experimento (1 h 50 min). Una medición falló por un error transitorio de PySpark en Windows (borrado de una carpeta temporal bloqueada). Claude lo diagnosticó y se repitió con --reanudar.
- Una revisión comprobó que los datos eran íntegros (144 mediciones, recalculadas). Speedup con 16 hilos: rechazados 4,9, limpieza 4,3, CSV 2,6, GBT 2,4, regresión logística 1,9, Parquet 1,5 y .gz 1,0.

### Errores que la IA ha detectado

- Los resultados corrigieron hipótesis previas de la IA. Hay un coste fijo de unos 5 segundos por consulta, que explica que Parquet y CSV empaten con 16 hilos. El freno del entrenamiento no era que GBT sea secuencial, sino la lectura y preparación de datos (unos 35 s que no bajan con más hilos).
- La revisión encontró afirmaciones erróneas en el informe. "El menor speedup es Parquet" no excluía el .gz. "Amortización en 203 consultas" se basaba en una diferencia dentro del ruido. "388 MB leídos" era en realidad el tamaño total.
- El error transitorio de Windows en la medición, que se diagnosticó sin invalidar el resto.

### Errores que ha cometido la IA

- Afirmó que el freno del entrenamiento era que GBT es secuencial. Los datos de las mediciones lo desmintieron.
- Redactó las tres afirmaciones erróneas del informe citadas arriba. La revisión posterior las detectó y se corrigieron.
- Los límites de la IA se vieron en esta fase. Un subagente se cortó por el límite de uso y el trabajo dependió de que el alumno ejecutara el experimento completo.

### Prompt que habría servido para iniciar la fase

```
Contexto: trabajo final de Spark con Lending Club, ya con la limpieza y los modelos funcionando. Mi portátil tiene un Ryzen 7 de 8 núcleos y 16 hilos, 15 GB de RAM y Spark 4.2.1 en local, en Windows. En la semana 8 de la asignatura medimos speedup y vimos la ley de Amdahl. Quiero un experimento de escalabilidad que se pueda explicar en el informe.

Objetivo: medir cómo cambia el tiempo al usar de 1 a 16 hilos en cuatro cosas: la limpieza, consultas sobre distintos formatos (CSV, CSV comprimido en .gz, Parquet y el dataset de rechazados), el entrenamiento de modelos y el efecto del volumen de datos. Quiero interpretar los resultados, no solo tabularlos.

Restricciones: cada medición debe usar un proceso de Spark nuevo, con calentamiento y al menos tres repeticiones, y debe poder reanudarse si falla una medición (en Windows pueden fallar al borrar carpetas temporales). Registra el tiempo de cada fase (lectura, preparación y cómputo) para separar costes fijos de la parte paralelizable. Deja los resultados en un fichero que el informe lea. Ten en cuenta que un fichero .gz no es divisible. Haz una prueba corta con muestra antes de lanzar la ejecución larga y estima su duración total.

Entregable: los scripts, el fichero de resultados con todas las mediciones y una tabla de speedup por experimento y número de hilos.

Verificación: no des por hecha ninguna explicación del comportamiento (por ejemplo, que un modelo sea secuencial) sin contrastarla con las mediciones por fase. Un revisor independiente recalcula las cifras a partir de los datos brutos y comprueba cada frase del informe sobre escalabilidad, incluidas las comparaciones (que cumplan sobre el conjunto correcto) y las diferencias que puedan estar dentro del ruido.
```

## Fase 8. Organización del trabajo con IA (sección transversal)

### En qué ha ayudado la IA

- Claude coordinó subagentes especializados (análisis de datos, notebook, scripts, informe, revisores de solo lectura y validación con DuckDB). El alumno pidió explícitamente revisores independientes varias veces.
- Para la versión 2 se usó una especificación común y un contrato de ficheros de resultados, de modo que los subagentes trabajaran sobre las mismas definiciones. Antes de la ejecución larga se hizo una revisión cruzada, que estimó como bajo el riesgo de que un assert detuviera la ejecución.
- Las validaciones con muestra del 5 % en el contenedor sirvieron para detectar errores antes de gastar más de una hora de ejecución en el portátil. DuckDB sirvió como contraste independiente de las cifras de Spark.

### Errores que la IA ha detectado

- Los revisores independientes detectaron errores de las propias IA que escribieron el código y los textos (fases 5, 6 y 7). Ningún revisor encontró fallos que invalidaran los resultados de v1, pero sí problemas de diseño, de interpretación y de redacción.
- Una revisión detectó que se había perdido una corrección por un conflicto con una edición del alumno (fase 5). Esto dio lugar a la práctica de copias de seguridad y comprobación de md5.

### Errores que ha cometido la IA

- Dependencias de la configuración. La IA no podía ejecutar en el portátil (el contenedor tenía 2 cores y 7 GB y la JVM llegaba a quedarse sin memoria en las validaciones). No anticipó el consumo de memoria de la ejecución real (fase 5).
- Sobrescritura de un fichero editado por el alumno (fase 5).
- Decisiones iniciales que el alumno tuvo que corregir, como recomendar el dataset ya descargado (fase 1) o atribuir al enunciado un requisito que era una propuesta propia (fase 2). El alumno corrigió el criterio de la IA en varias ocasiones: más opciones de dataset, que el informe no incluya los .py, el tamaño de la partición temporal, la necesidad de corregir la censura aunque existiera el experimento C.
- El sistema de permisos bloqueó a un subagente y Claude pidió confirmación al alumno antes de subir ficheros. No fue un error de la IA, pero muestra que la autonomía estaba limitada y requería decisiones humanas.

### Prompt que habría servido para iniciar la fase

```
Contexto: voy a hacer el trabajo final de Spark de un máster con tu ayuda y con subagentes. Yo soy responsable de las decisiones y de lo que se entregue. Ejecuto todo lo pesado en mi portátil Windows (15 GB de RAM, Spark en local) y tú solo dispones de un contenedor de 2 cores y 7 GB. Voy a editar ficheros por mi cuenta mientras trabajas.

Objetivo: acordar cómo trabajamos antes de empezar, para que los errores se detecten pronto y se pueda saber qué hizo la IA y qué hice yo.

Reglas de trabajo que te pido:
1. Antes de ejecutar algo largo en mi portátil, pruébalo con una muestra del 5 % y calcula el consumo de memoria del peor caso.
2. Si repartes trabajo entre subagentes, escribe antes una especificación común y un contrato de ficheros de resultados.
3. Tras cada hito, un revisor independiente de solo lectura comprueba datos, código y textos. No debe ver las conclusiones del autor.
4. Cualquier cifra que cites debe estar medida (con DuckDB o con los ficheros de resultados) y cualquier suposición debe marcarse como tal.
5. Antes de modificar un fichero, haz una copia de seguridad y comprueba que no lo he cambiado yo (md5).
6. Cuando haya varias opciones, dame alternativas con sus costes y espera mi decisión. Marca como propuesta tuya lo que lo sea.
7. Al final de cada fase dime qué solo has probado con muestra o con datos sintéticos.

Entregable: seguimiento breve, al final de cada fase, de decisiones tomadas (y por quién), errores encontrados, cómo se detectaron y qué queda sin verificar.

Verificación: cada vez que te pida una revisión, recibiré una lista de hallazgos con evidencia y no un resumen general.
```