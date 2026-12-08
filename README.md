# Detector de Comportamiento Sospechoso en Cámaras de Seguridad

Proyecto académico (Tópicos y Programación Avanzada, UAGRM, 8vo semestre):
sistema que analiza fragmentos de video de cámaras de seguridad y clasifica
si contienen comportamiento sospechoso (peleas, forcejeos, asaltos) o
actividad normal.

## Proyecto final individual: agente de revisión de grabaciones

Este repositorio es el **fork individual de Lorgio (P2)**. Tiene dos partes:

- **Entrega formal: el agente** (esta sección), según el enunciado del
  proyecto final.
- **Complemento: la fase MLOps** (sección siguiente), que el docente pidió en
  clase.

Sobre Vigía agrega un
agente de IA: un LLM local decide si pedir información, llamar a la API de
Vigía o responder, y pide aprobación humana antes de registrar un incidente.

- **Versión base:** `ary10220/Security`, commit `0bd7507` (3 nov 2026). Lo
  posterior es del proyecto final: `git log --oneline 0bd7507..HEAD`.
- **Informe:** [`docs/agente/informe.md`](docs/agente/informe.md). Diseño:
  [`docs/agente/diseno.md`](docs/agente/diseno.md). Pruebas:
  [`docs/agente/pruebas/resultados.md`](docs/agente/pruebas/resultados.md).

### Instalación y ejecución

Requisitos: Python 3.10–3.12, Node 20+ y [Ollama](https://ollama.com).

```bash
# 1. Python (desde la raíz del repo)
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Pesos entrenados: no están en git. Copiar a artifacts/
#    model_mobilenet_lstm.pt, model_interior.pt y model_exterior.pt
#    (carpeta modelos_entrenados del Drive del grupo).

# 3. LLM local
ollama pull qwen2.5:7b

# 4. Frontend
cd frontend && npm install && cd ..
```

Levantar los tres servicios, cada uno en su terminal (Ollama ya corre solo):

```bash
uvicorn api.main:app --port 8000          # API de Vigía
uvicorn agent.server:app --port 8001      # servicio del agente
cd frontend && npm run dev                # web: http://localhost:5173/#asistente
```

Pruebas:

```bash
pytest tests/test_agent_tools.py tests/test_agent.py tests/test_run_log.py tests/test_agent_server.py
cd frontend && npm test
python -m scripts.casos_agente --video <clip.avi>            # casos 1-4, API encendida
python -m scripts.casos_agente --video <clip.avi> --casos 5  # caso 5, API apagada
```

Sin la web: `python -m agent "revisa este video" --video <clip.avi>`.

## Proyecto final individual: fase MLOps

Entrenamiento trazado en MLflow, data drift y concept drift, despliegue con
Docker y Kubernetes y una UI sencilla. Informe:
[`docs/mlops/informe.md`](docs/mlops/informe.md). Cifras:
[`docs/mlops/resultados.md`](docs/mlops/resultados.md).

Requisitos extra: `pip install -r requirements-mlops.txt` y Docker Desktop con
Kubernetes activado.

```bash
# Entrenar y registrar en MLflow (experimento y modelo vigia-peleas)
python -m mlops.train --dataset-path <rwf2000> --model mobilenet_lstm --run-name mobilenet_lstm-cpu-300
mlflow ui --backend-store-uri sqlite:///mlflow.db          # http://localhost:5000

# Drift sobre una versión del registro
python -m mlops.data_drift --dataset-path <rwf2000> --model-version 1
python -m mlops.concept_drift --dataset-path <rwf2000> --model-version 1

# Exportar la versión, construir las imágenes y desplegar
python -m mlops.export_model --version 1
docker build -f deploy/api.Dockerfile -t vigia-api:v1 .
docker build -f deploy/ui.Dockerfile -t vigia-ui:v1 .
kubectl apply -f deploy/k8s/vigia.yaml                    # UI en http://localhost:30080
```

Prueba local sin Kubernetes: `docker compose -f deploy/docker-compose.yml up --build`
(UI en http://localhost:8080). Tests: `pytest tests/test_mlops_*.py`.

## Stack

- **Modelo:** MobileNetV2 pre-entrenado (ImageNet) como extractor de
  features + BiLSTM para la componente temporal. Transfer learning.
- **Entrenamiento:** PyTorch 2.3, torchvision.
- **Preprocesamiento:** OpenCV + NumPy. Se extraen 16 frames espaciados
  uniformemente por clip.
- **Backend:** FastAPI + Uvicorn.
- **Frontend:** Vue 3 + Vite.

## Estructura del repo

```
.
├── data/              # Datasets (contenido ignorado por git, ver data/README.md)
├── src/
│   ├── preprocessing/ # Extraccion y normalizacion de frames
│   └── models/        # Definicion del modelo y entrenamiento
├── api/               # Servicio FastAPI
├── frontend/          # Cliente Vue
├── notebooks/         # Exploracion y prototipos
├── tests/             # pytest
├── artifacts/         # Pesos entrenados (ignorados por git)
└── docs/              # Documentacion adicional
```

## Notebooks

| Notebook | Contenido |
|---|---|
| `01_explore_dataset.ipynb` | Metadatos de un video y muestreo de 16 frames. |
| `02_eda_datasets.ipynb` | EDA de los datasets: clases, integridad, duración, fps, resolución. Necesita los videos en `data/raw/`. |
| `03_comparar_frames.ipynb` | Comparación de 8, 16 y 32 frames (cobertura y costo). Lee la tabla que genera el 02 en `data/processed/`, así que se ejecuta después. |

## Instalación

> _Pendiente de completar en la fase 2._

Pasos aproximados:

```bash
# 1. Clonar
git clone <url-del-repo>
cd security

# 2. Entorno virtual
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 3. Dependencias
pip install -r requirements.txt
```

> **Versión de Python:** usar 3.10–3.12. `requirements.txt` fija
> `torch==2.3.1`, que no tiene instalador para Python 3.13/3.14. Con una versión
> más nueva de Python hay que instalar un torch más reciente (en la máquina de
> Grageda, con Python 3.14 y torch 2.14 en CPU, los tests pasan).

Para los notebooks de EDA hacen falta los videos en `data/raw/` (ver
[`data/README.md`](data/README.md)) y ejecutarlos en orden: 02 y luego 03.

## API

```bash
uvicorn api.main:app --reload
```

Abrir http://localhost:8000/docs para probar los endpoints desde el navegador.

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/health` | Estado de la API, si hay modelo entrenado (`model_loaded`) y `device` |
| GET | `/metrics` | Métricas de test de `artifacts/metrics_<modelo>.json` |
| POST | `/predict` | Video en el campo `file` (+ `threshold` opcional): veredicto y timeline por tramos de 2 s |
| POST | `/predict/clip` | Igual, solo entre `start_sec` y `end_sec` |
| GET | `/preprocessing_demo?video_id=...` | Los 16 frames extraídos de un video ya analizado, en base64 |

- Carga `artifacts/model_mobilenet_lstm.pt` (otro modelo con `MODEL_NAME=resnet_lstm`).
  Si no existe, arranca con pesos random y `/health` responde `model_loaded: false`.
- Rechaza con 400 un video vacío, que no sea `.mp4`/`.avi`/`.mov` o un umbral fuera de
  [0, 1]; con 413 uno de más de 100 MB o 2 minutos; con 415 un cuerpo que no sea multipart.

## Equipo

Ver [`CONTRIBUCIONES.md`](CONTRIBUCIONES.md) para el detalle del aporte
de cada integrante.

- P1 — Ariany Claure
- P2 — Lorgio
- P3 — Diego
- P4 — Grageda

## Convenciones

- Reglas de código, Git y commits en [`CLAUDE.md`](CLAUDE.md).
- Commits en formato Conventional Commits (en español, título ≤60 chars).
- Nunca pushear directo a `main`: siempre PR desde una rama `feat/*` o
  `fix/*`.
