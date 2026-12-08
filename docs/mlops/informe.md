# Informe: fase MLOps de Vigía

**Complemento del proyecto final individual.** Lorgio (P2), Tópicos y
Programación Avanzada, UAGRM, semestre II-2026. Repositorio
`Lorgio09/vigia-agente`, rama `feat/mlops`.

La entrega formal del proyecto final es el **agente**, según el enunciado
escrito; su informe es [`docs/agente/informe.md`](../agente/informe.md). Esta
fase responde a lo que el docente pidió en clase y se presenta como
complemento.

## 1. Qué se pidió y dónde está

| Pedido del docente | Implementación | Evidencia |
|---|---|---|
| Entrenamiento del modelo | `mlops/train.py` (MobileNetV2 + BiLSTM, CPU) | 2 corridas en MLflow, sección 3 |
| Trazabilidad en MLflow | parámetros, métricas por época, artefactos, linaje de datos, commit, Model Registry `vigia-peleas` | experimento `vigia-peleas` |
| Data drift | `mlops/data_drift.py` (KS y PSI sobre 5 características) | `docs/mlops/data_drift/`, sección 4 |
| Concept drift | `mlops/concept_drift.py` (detector DDM) | `docs/mlops/concept_drift/`, sección 5 |
| Despliegue con Docker | `deploy/api.Dockerfile`, `deploy/ui.Dockerfile`, `deploy/docker-compose.yml` | imágenes `vigia-api:v1` y `vigia-ui:v1` |
| Despliegue con Kubernetes | `deploy/k8s/vigia.yaml` | `kubectl -n vigia get pods`, sección 6 |
| Consumo con una UI sencilla | `deploy/ui/index.html` (una página) | http://localhost:30080 |

Las cifras completas están en [`resultados.md`](resultados.md). Esta fase no
depende del agente (`agent/`): usa la misma API de Vigía, pero entrenada,
registrada y desplegada por su cuenta.

## 2. Arquitectura

```mermaid
flowchart LR
    D[(RWF-2000<br/>400 clips)] --> T[mlops/train.py]
    T -->|parámetros, métricas,<br/>artefactos, commit| M[(MLflow<br/>tracking + registry)]
    M -->|versión N| E[mlops/export_model.py]
    E --> I[Imagen vigia-api:v1]
    M -->|versión N| DD[data_drift.py<br/>concept_drift.py]
    DD -->|pruebas y gráficos| M
    subgraph K8s [Kubernetes · namespace vigia]
        U[vigia-ui<br/>nginx · NodePort 30080] -->|/api| S[Service vigia-api]
        S --> P1[API réplica 1]
        S --> P2[API réplica 2]
    end
    I --> P1 & P2
    B[Navegador] --> U
```

## 3. Entrenamiento y trazabilidad

`mlops/train.py` reutiliza el entrenamiento del grupo (mismo modelo,
preprocesamiento de 16 frames y split por video fuente) y agrega el registro
en MLflow. En cada corrida se guarda:

- **Parámetros:** modelo, tamaños de las particiones, lote, épocas, lr,
  paciencia, semilla, frames, tamaño de imagen, versión de torch.
- **Métricas por época:** pérdida de entrenamiento y validación, exactitud y F1
  de validación, lr. **Métricas finales de test:** exactitud, F1, recall y
  precisión de Fight, ms por clip.
- **Artefactos:** matriz de confusión, curva de entrenamiento, log, reporte
  JSON, checkpoint y el modelo PyTorch con su firma de entrada y salida.
- **Linaje:** `particiones.csv` con los clips exactos de cada partición (sin
  rutas locales) y su SHA-256 como etiqueta; el commit de git y `git_sucio`,
  que avisa si había cambios sin commitear.

| Versión | Corrida | Exactitud | F1 | Recall Fight | Tiempo |
|---|---|---|---|---|---|
| **v1, desplegada** | `mobilenet_lstm-cpu-300` | 64,0 % | 0,638 | 0,72 | 12,2 min |
| v2 | `mobilenet_baseline-cpu-300` | 66,0 % | 0,659 | 0,62 | 8,8 min |

Se despliega v1 porque detecta más peleas; 2 puntos de exactitud en 100 clips
no son una diferencia real.

**Cadena de trazabilidad:** la UI llama a `GET /api/model_info` → la API
responde versión 1, corrida `d87e939d…` y commit `013bc8c` → en MLflow esa
corrida tiene los parámetros, las métricas y `particiones.csv` → con el commit
se recupera el código exacto. De una predicción se llega hasta los datos y el
código que la produjeron.

## 4. Data drift

**Qué es:** cambia la distribución de las entradas, P(X). Se detecta sin
etiquetas, comparando características de los videos nuevos con las del
entrenamiento.

**Cómo:** por clip se calculan brillo, contraste, nitidez (varianza del
laplaciano), movimiento (diferencia entre frames) y alto en píxeles. Se compara
la referencia (100 clips de `train/`) con 100 clips de `val/` en tres
escenarios, dos de ellos simulados. Prueba de Kolmogórov-Smirnov por
característica con p < 0,01 (corrección de Bonferroni por 5 pruebas).

| Escenario | Drift detectado (KS) | Exactitud del modelo |
|---|---|---|
| control | ninguno | 64 % |
| cámara nocturna (simulada) | brillo, contraste, nitidez, movimiento | 66 % |
| baja resolución (simulada) | nitidez, alto en píxeles | 63 % |

**Conclusiones:** el detector no da falsas alarmas en el control y encuentra
exactamente lo que se alteró. Pero el drift en las entradas **no bajó la
exactitud**: por eso no alcanza con vigilar entradas. El PSI se calculó y se
descartó como criterio: con 100 clips supera 0,2 incluso en el control.

## 5. Concept drift

**Qué es:** cambia P(y|x): el mismo video pasa a tener otra etiqueta correcta.
Las entradas no cambian, así que las pruebas de data drift no lo ven.

**Cómo:** flujo de los 100 clips de `val/` en orden aleatorio. Desde el clip 50
cambia el criterio (simulado: en un gimnasio de artes marciales las peleas son
sparring, normales). El detector DDM (Gama et al., 2004) sigue la tasa de error
y su desvío; avisa a 2 desvíos del mínimo y declara drift a 3.

| | Antes | Después |
|---|---|---|
| Exactitud | 64 % | 36 % |

DDM avisa en el **clip 51** y confirma en el **clip 79**, sin alarmas antes del
cambio. La prueba KS sobre las entradas de antes y después no encuentra nada
(p ≥ 0,55). La respuesta en un sistema real sería reentrenar con el criterio
nuevo; aquí se detecta, no se reentrena.

## 6. Despliegue

- **Docker:** la imagen de la API parte de `python:3.12-slim`, instala PyTorch
  desde el índice de CPU (el de PyPI agrega ~2 GB de CUDA que no se usan) y
  copia `src/`, `api/` y el modelo exportado del registro. Corre sin root. La
  UI es nginx con una página y redirige `/api/` a la API, así no hace falta CORS.
- **Kubernetes** (el de Docker Desktop, que usa las imágenes locales):
  - `Deployment vigia-api` con **2 réplicas**, límites de CPU y memoria,
    `readinessProbe` (no recibe tráfico hasta cargar el modelo) y
    `livenessProbe` (se reinicia si deja de responder), ambas sobre `/health`.
  - `Service vigia-api` (ClusterIP, solo interno) y `Service vigia-ui`
    (NodePort 30080, entrada desde el navegador).
- **Prueba de autorreparación:** al borrar un pod de la API, Kubernetes creó
  otro; mientras tanto la API siguió respondiendo 200 con la otra réplica.

## 7. Cómo reproducirlo

```bash
pip install -r requirements.txt -r requirements-mlops.txt
python -m mlops.train --dataset-path <rwf2000> --model mobilenet_lstm --run-name mobilenet_lstm-cpu-300
python -m mlops.data_drift --dataset-path <rwf2000> --model-version 1
python -m mlops.concept_drift --dataset-path <rwf2000> --model-version 1
mlflow ui --backend-store-uri sqlite:///mlflow.db          # http://localhost:5000

python -m mlops.export_model --version 1
docker build -f deploy/api.Dockerfile -t vigia-api:v1 .
docker build -f deploy/ui.Dockerfile -t vigia-ui:v1 .
kubectl apply -f deploy/k8s/vigia.yaml                    # http://localhost:30080
```

## 8. Limitaciones

- **Pocos datos:** 400 clips reales (300 de entrenamiento, 100 de test). Las
  cifras son una estimación con mucho ruido; el entrenamiento en GPU del grupo
  con RWF-2000 completo llegó a 73 %.
- **Drift simulado:** no hay datos de producción. Los escenarios de cámara
  nocturna, baja resolución y cambio de criterio son transformaciones
  controladas, y así se presentan.
- **MLflow corre local** (SQLite), fuera del clúster. En un entorno real sería
  un servidor compartido con almacenamiento de artefactos.
- **Sin reentrenamiento automático:** los detectores avisan, pero no disparan
  un nuevo entrenamiento.
- **Imagen de 2,1 GB**, por PyTorch. Se podría reducir exportando a ONNX.

## 9. Declaración de uso de IA

- **Claude Code (Claude Opus 5.5, Anthropic)** se usó como asistente de
  programación en esta fase. Redactó la mayor parte de `mlops/`, `deploy/`,
  los tests y los borradores de este informe.
- **Decisiones mías:** hacerlo en mi fork, entrenar en CPU con el subconjunto, desplegar la versión 1 y qué entra en
  cada commit. Cada commit lo hice yo.
- **Verificación:** todas las cifras de este informe se midieron en mi máquina
  y están registradas en MLflow o en `docs/mlops/`.
