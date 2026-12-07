# Fase MLOps: resultados medidos (7 dic 2026)

Todo lo de esta página se midió en una laptop (CPU, 16 hilos) y quedó registrado
en MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`, experimentos
`vigia-peleas` y `vigia-drift`). Las figuras y tablas están en esta carpeta.

## Datos

Copia parcial de RWF-2000 (`rwf2000_ariany`): tiene los 1681 nombres de archivo,
pero solo 400 clips con contenido (300 de `train/` y 100 de `val/`); los demás
son archivos de 0 bytes. Son justo los clips que elige la semilla 42, así que
el entrenamiento y el test usan clips reales. Todos los resultados de abajo
salen de esos 400 clips: son una prueba chica y las diferencias de pocos puntos
no son significativas.

## 1. Entrenamiento (experimento `vigia-peleas`)

| Versión del registro | Corrida | Exactitud test | F1 macro | Recall Fight | Mejor época | Tiempo |
|---|---|---|---|---|---|---|
| **v1 (desplegada)** | `mobilenet_lstm-cpu-300` | 64,0 % | 0,638 | 0,72 | 2 de 4 | 12,2 min |
| v2 | `mobilenet_baseline-cpu-300` | 66,0 % | 0,659 | 0,62 | 3 de 5 | 8,8 min |

- 259 clips de entrenamiento, 41 de validación interna (separados por video
  fuente) y 100 de test. Semilla 42, Adam con lr 1e-4, parada temprana.
- Se despliega v1: detecta más peleas (recall 0,72 contra 0,62) y la diferencia
  de exactitud (2 puntos en 100 clips) está dentro del ruido.
- La corrida v2 quedó con `git_sucio=true`: había archivos nuevos sin commitear
  al arrancarla. El código de entrenamiento era el mismo del commit; la etiqueta
  lo deja registrado.

## 2. Data drift (corrida `data-drift`, modelo v1)

Referencia: 100 clips de `train/`. Actual: 100 clips de `val/` en tres
escenarios. Drift si la prueba KS da p < 0,01 (0,05 / 5 características).

| Escenario | Características con drift (KS) | Exactitud del modelo | P(Fight) media |
|---|---|---|---|
| control (sin cambios) | ninguna | 64 % | 0,52 |
| cámara nocturna (simulada) | brillo, contraste, nitidez, movimiento | 66 % | 0,51 |
| baja resolución 160x120 (simulada) | nitidez, alto en píxeles | 63 % | 0,52 |

- **El detector no da falsas alarmas:** en el control ninguna característica
  cambia (todas con p > 0,36).
- **Detecta lo que se cambió:** la cámara nocturna mueve el brillo de 97 a 31 y
  la baja resolución deja todos los clips en 120 px de alto.
- **Drift en las entradas no implica que el modelo empeore:** la exactitud no
  bajó en ningún escenario (las diferencias de 1–2 puntos son ruido con 100
  clips). Por eso se vigilan las entradas y, aparte, los errores (sección 3).
- **El PSI no sirve con muestras tan chicas:** con 100 clips y 10 intervalos
  da entre 0,21 y 0,33 incluso en el control, por encima del umbral habitual
  de 0,2. Se reporta, pero la decisión se toma con KS.

## 3. Concept drift (corrida `concept-drift`, modelo v1)

Flujo de los 100 clips de `val/` en orden aleatorio. Desde el clip 50 cambia
el criterio (simulado: gimnasio de artes marciales, las peleas pasan a ser
normales). Los videos son de la misma población antes y después.

| | Antes del cambio | Después del cambio |
|---|---|---|
| Exactitud del modelo | 64 % | 36 % |

- **DDM avisa (warning) en el clip 51** y **confirma el drift en el 79**, 29 clips
  después del cambio. No hubo alarmas antes del cambio.
- **La prueba de data drift no ve nada:** KS entre los clips de antes y después
  da p ≥ 0,55 en las cinco características. Es la diferencia entre los dos
  tipos de drift: en este caso solo se nota mirando los errores, y para eso
  hacen falta etiquetas (por ejemplo, las que confirma un operador).
- La caída en el gráfico es gradual porque la exactitud se promedia en
  ventanas de 30 clips.

## 4. Despliegue

- Imágenes: `vigia-api:v1` (2,1 GB, PyTorch para CPU y el modelo v1 exportado
  de MLflow) y `vigia-ui:v1` (74 MB, nginx).
- Kubernetes de Docker Desktop: 2 réplicas de la API con `readinessProbe` y
  `livenessProbe` sobre `/health`, la UI en `localhost:30080`.
- Prueba de autorreparación: al borrar un pod de la API, Kubernetes creó otro
  y la API siguió respondiendo 200 con la otra réplica mientras tanto.
- `GET /api/model_info` responde qué versión del registro está desplegada
  (v1, corrida `mobilenet_lstm-cpu-300`, commit `013bc8c`).
