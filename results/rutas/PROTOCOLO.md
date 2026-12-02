# Protocolo de rutas: ¿por qué calles va la gente?

Fijado el 9 de noviembre de 2026, antes de calcular ninguna predicción con estos datos.

Hasta ahora solo se ha validado **a dónde** va la gente. Aquí se pregunta **por dónde**. Dos pruebas
independientes con datos públicos.

## R1. Conteos de bicis en cruces de Cambridge (Miovision)

- **Datos:** conteos Miovision de la ciudad de Cambridge (portal abierto, `jwtp-n65u`), clase
  `Bicycle`, 1 de julio a 31 de agosto de 2026 (62 días), sumados por cruce, brazo de entrada y
  brazo de salida. 20 cruces; el de Alewife Brook Parkway queda fuera de la red (fuera de la caja del
  extracto OSM). Coordenadas de los cruces sacadas de los nombres de calle en OSM.
- **Demanda:** los viajes Bluebikes de julio y agosto de 2026, como matriz origen-destino entre
  estaciones. Los conteos incluyen a todos los ciclistas, no solo Bluebikes; por eso la medida
  principal compara **repartos dentro de cada cruce**, no volúmenes absolutos.
- **Predicción, sin ajustar nada a los conteos:** flujo esperado por arista con los parámetros ya
  estimados en la validación de destinos (julio 2026 → agosto 2026):
  1. camino más corto (asignación todo o nada);
  2. camino más corto + tipo de vía (ciclovía ×0,8, arterial ×1, peatonal ×1,5, contrasentido ×4);
  3. integral de caminos, θ = 32;
  4. integral de caminos + tipo de vía, θ = 64 (ciclovía ×0,8, arterial ×1,5, peatonal ×1,5,
     contrasentido ×4).
  En la integral de caminos el flujo por arista es el número esperado de pasos por ella:
  n(i→j) = Σ_od T_od · Z(o,i)·W(i,j)·Z(j,d) / Z(o,d).
- **Medida principal:** en cada cruce, el reparto del tráfico ciclista **que entra** y **que sale**
  por cada brazo (8 rumbos). Error absoluto medio entre reparto observado y predicho, ponderado por
  el volumen del cruce. IC 95 % de las diferencias entre modelos por bootstrap de cruces.
- **Secundaria:** correlación de Spearman entre volumen observado y predicho por brazo.

## R2. Trazas GPS públicas de OpenStreetMap (Boston–Cambridge y Gran Concepción)

- **Datos:** puntos GPS públicos de la API de OSM en la caja de Bluebikes y en la del Gran
  Concepción (−73,22 a −72,95; −37,05 a −36,70). Solo trazas con hora (las "trackable" e
  "identifiable"). El modo se infiere por la velocidad mediana: 2,5–7 km/h a pie, 8–30 km/h bici,
  más de 30 km/h auto (descartado lo ambiguo).
- **Emparejamiento con la red:** cada punto se lleva al nodo más cercano a menos de 25 m; los
  huecos se rellenan con el camino más corto si son de menos de 300 m; si no, la traza se corta.
  Se quedan los recorridos de al menos 10 pasos y 500 m.
- **Modelos, por modo y ciudad:**
  1. camino más corto con desvío aleatorio: con probabilidad 1−ε se da el paso del camino más corto
     hacia el destino, y con ε se elige un vecino al azar (ε ajustado);
  2. igual con coste por tipo de vía;
  3. integral de caminos: π(i→j) = W(i,j)·Z(j,d)/Z(i,d), θ ajustado;
  4. integral de caminos + tipo de vía.
- **Partición:** trazas al azar en dos mitades (semilla 2015); ajuste en una, prueba en la otra.
- **Medida:** log-verosimilitud por paso de la ruta observada en prueba. IC 95 % por bootstrap de
  trazas.

## Cautelas fijadas de antemano

- Las trazas de OSM las sube gente que mapea: no son una muestra representativa.
- Los conteos son de 19 cruces: un IC ancho es lo esperable.
- Se informará de todo, salga lo que salga.

## Enmienda 1 a R1 (9/11/2026, tras la primera ejecución y antes de interpretar resultados)

La primera ejecución dio un error de reparto de ≈ 0,55 en todos los modelos y correlaciones
negativas. Al revisar la tabla de brazos se vio que **Miovision etiqueta los brazos con rumbos
nominales** (casi siempre N, E, S y W) aunque la calle vaya en diagonal: por ejemplo, en Mass Ave y
Vassar St los brazos reales están a NE, SE, SW y NW y Miovision los llama N, E, S y W. Es un problema
de definición de los datos, no del modelo. Cambios, que solo usan la geometría y las etiquetas (no los
volúmenes):

1. En cada cruce se busca el giro común de las etiquetas (entre −44° y +44°) que mejor encaja con los
   rumbos reales de los brazos de la red, y cada brazo de la red se asigna a la etiqueta más cercana
   tras ese giro.
2. Se excluyen los cruces donde **todos** los modelos predicen menos de 50 pasos de Bluebikes en los
   dos meses: allí la demanda Bluebikes no llega y el reparto no se puede predecir.

Se informará también del resultado de la primera ejecución.

## Enmienda 2 a R2 (9/11/2026, tras la primera ejecución en Concepción)

En la primera ejecución los dos modelos quedaron cerca de un paseo al azar y los parámetros se
fueron al borde de la rejilla (ε = 0,5; θ = 2). El diagnóstico mostró que **un 10 % de los pasos a pie
y en bici eran retrocesos inmediatos** (i → j → i): es el ruido del GPS al llevar cada punto al nodo
más cercano, con nodos a pocos metros. Los retrocesos de verdad son raros. Cambios:

1. Tras emparejar, se eliminan los retrocesos inmediatos (i → j → i pasa a i), de forma repetida.
2. Las rejillas se amplían para que el óptimo no quede en el borde: ε hasta 0,9 y θ desde 0,5.

Los resultados de la primera ejecución se guardan en `ejecucion1_sin_enmienda/` y se informará de ellos.
