# Resultados de rutas: ¿por qué calles va la gente?

Protocolo y enmiendas: [PROTOCOLO.md](PROTOCOLO.md).

## En sencillo

Aquí **la integral de caminos no gana**. Con conteos en cruces empata con el camino más corto, y con
trazas GPS reales el camino más corto con algún desvío al azar explica mejor cada paso, sobre todo en
auto. La gente elige destinos como si sopesara muchas rutas, pero, una vez decidida, **sigue rutas
bastante cercanas a la más corta**. Eso apunta a usar la energía libre para decidir a dónde ir y una
regla más determinista (θ alto o el camino más corto) para dibujar la ruta.

## R1. Conteos de bicis en 17 cruces de Cambridge (Miovision, julio y agosto de 2026)

Con la enmienda 1 (etiquetas nominales de los brazos). Fracción del tráfico de cada cruce repartida
en el brazo equivocado (menos es mejor), y correlación de Spearman de volúmenes por brazo:

| Modelo (parámetros fijados de Bluebikes) | Error de reparto | Spearman |
| --- | --- | --- |
| Camino más corto | 0,276 | 0,48 |
| Camino más corto + tipo de vía | 0,284 | 0,51 |
| Integral de caminos | **0,263** | 0,41 |
| Integral de caminos + tipo de vía | 0,295 | 0,53 |

- Integral − camino más corto: reduce el error 0,013 [−0,017; 0,044]. Empate.
- Integral + tipo − integral: lo empeora 0,032 [0,004; 0,064]. El tipo de vía estimado con destinos
  no mejora el reparto en cruces.
- Primera ejecución sin enmienda (etiquetas mal casadas): error ≈ 0,55 en todos.

## R2. Trazas GPS públicas de OSM en el Gran Concepción

Con la enmienda 2 (retrocesos del GPS eliminados y rejillas ampliadas). Log-verosimilitud por paso en
trazas de prueba:

| Modo (rutas) | Camino más corto + desvío | Integral de caminos | Integral − camino más corto |
| --- | --- | --- | --- |
| A pie (35) | −0,742 | −0,765 | −0,023 [−0,152; 0,080] |
| Bici (196) | −0,722 | −0,753 | −0,031 [−0,066; 0,007] |
| Auto (83) | **−0,264** | −0,337 | **−0,073 [−0,105; −0,035]** |

- Sin la enmienda, todo quedaba cerca de un paseo al azar y los parámetros en el borde de la
  rejilla; la conclusión no cambia.
### Boston–Cambridge, bici (1.296 rutas, 49.982 pasos; 6 de las 8 teselas, algunas incompletas por cortes del servidor de OSM)

| Modelo | LL por paso (prueba) |
| --- | --- |
| Camino más corto + desvío (ε = 0,30) | **−0,593** |
| Camino más corto + desvío + tipo de vía | −0,595 |
| Integral de caminos (θ = 16) | −0,655 |
| Integral de caminos + tipo de vía (θ = 8; ciclovía ×0,8, peatonal ×1,5, contrasentido ×2) | −0,631 |

- Integral − camino más corto + desvío: −0,062 [−0,097; −0,034].
- Con tipo de vía: −0,036 [−0,048; −0,022].
- El tipo de vía sí mejora a la integral en las rutas: +0,024 [0,005; 0,045].

Mismo resultado que en Concepción, ahora con muchas más rutas: paso a paso, la gente va más pegada a
la ruta más corta de lo que supone la integral de caminos.

## Cautelas

- Las trazas de OSM las suben quienes mapean: no son trayectos típicos.
- El emparejamiento con la red es sencillo (nodo más cercano a menos de 25 m).
- Los conteos incluyen a todos los ciclistas, y la demanda se aproxima con Bluebikes.
