# Contexto del proyecto

Proyecto académico: detector de comportamiento sospechoso en cámaras de
seguridad (peleas, forcejeos, asaltos). Materia Tópicos y Programación
Avanzada, UAGRM. Entrega 2 de noviembre 2026, presentación 3 de noviembre.

Grupo de 4 integrantes. El ingeniero evalúa commits individuales — cada
integrante debe poder EXPLICAR cualquier código que subió.

Plan completo en el doc "Plan Proyecto Integrador — Detección de
Comportamiento Sospechoso en Cámaras de Seguridad" compartido aparte.

## Stack

- Python 3.10+, PyTorch 2.3, torchvision, OpenCV, NumPy
- Backend: FastAPI + uvicorn
- Frontend: Vue 3 + Vite
- Modelo: MobileNetV2 pre-entrenado (ImageNet) + BiLSTM, transfer learning

## Reglas de código

- **Comentarios obligatorios en ESPAÑOL** en cada función, explicando qué
  hace y por qué. No comentar lo obvio (`i += 1  # incrementa i`), sí
  explicar decisiones ("extraemos 16 frames porque es el estándar de I3D
  y balancea costo/información").
- Docstrings en formato Google style para toda función pública.
- Nombres de variables en inglés (`frames`, `model`), textos de usuario
  y comentarios en español.
- Type hints en todas las funciones.

## Reglas de Git — CRÍTICAS

- NUNCA pushear directo a `main`. Siempre crear rama `feat/*` o `fix/*`
  y abrir Pull Request.
- Una rama por FEATURE, no por persona. Nombre corto: `feat/preprocess-frames`,
  no `feat/trabajo-de-princesa`.
- Mensajes de commit en formato Conventional Commits, CORTOS (≤60
  caracteres en el título):
  - `feat(preprocess): extraer 16 frames con opencv`
  - `fix(api): validar tamano maximo de video`
  - `docs(readme): agregar instrucciones de instalacion`
- Un commit = un cambio lógico. No commits gigantes.
- Cada 1-2 horas de trabajo = un commit.
- Cuando trabajás en pareja con otra integrante, agregar al final:
  `Co-authored-by: Nombre <email@dominio.com>`

## Qué NO hacer

- No `git push --force` en main.
- No cambiar el autor de los commits de otra persona.
- No borrar archivos de otras ramas sin preguntar.
- No commitear modelos entrenados (`.pt`, `.pth`), datasets crudos, `.venv/`,
  `__pycache__/` — todo eso va al `.gitignore`.
- No reimplementar el preprocesamiento en la API: la API carga el pipeline
  serializado y lo usa tal cual.

## Estructura esperada

Ver el plan compartido. Las carpetas principales son `data/`, `src/preprocessing/`,
`src/models/`, `api/`, `frontend/`, `tests/`, `docs/`, `notebooks/`.

## Integrantes

- P1 — Ariany
- P2 — Lorgio
- P3 — Diego
- P4 — Grageda

## Estado del proyecto (actualizado el 2 nov 2026)

Resumen para quien retome el trabajo con Claude. Es un estado, no un plan:
si algo cambia, actualizar esta sección en el mismo PR.

### Hecho
- **Datos:** RWF-2000 (2000 clips, Zenodo, CC BY 4.0) y Real Life Violence
  (2000 clips, Kaggle) están en el Drive del grupo en `datasets/`. Hockey Fight
  fue descargado por Diego. Detalle, licencias y estructura real en
  [`data/README.md`](data/README.md).
- **Preprocesamiento:** `src/preprocessing/video_pipeline.py` implementa los
  6 pasos (extraer 16 frames, resize+RGB, normalizar, augmentation solo con
  `train=True`, tensor `(16, 3, 224, 224)`, clase `VideoPreprocessor`), con
  tests en `tests/test_preprocessing.py`. `augment_frames` (Diego) sortea
  flip, recorte y jitter una vez por clip.
- **EDA (Grageda):** `src/preprocessing/dataset_metadata.py` (metadatos de
  videos y `threshold_shortcut`), `notebooks/02_eda_datasets.ipynb` y
  `notebooks/03_comparar_frames.ipynb`. La revisión y el complemento de Lorgio
  están en `CONTRIBUCIONES.md`.
- **Modelos, API y frontend:** `src/models/`, `api/` y `frontend/` implementados.
- **Entrenamiento:** dos corridas, ambas en `docs/informe.md`. (1) CPU, subset de
  una copia parcial de RWF-2000, con `scripts/train_local_cpu.py`: los tres
  modelos, métricas en `artifacts/cpu/`. La semilla elige los clips según la
  lista de archivos, así que con otra copia salen otros clips. (2) GPU,
  RWF-2000 completo, con `src/models/train.py`: los tres modelos, 400 clips de
  test, 73,0 % / 73,5 % / 74,3 % (`mobilenet_lstm` / `mobilenet_baseline` /
  `resnet_lstm`), métricas en `artifacts/`. La regla de resolución acierta 75 %
  en esos mismos clips: ningún modelo la supera, y por resolución el acierto es
  compatible con que la usen (informe §5.2). No presentar 73–74 % como prueba de
  que reconocen peleas.
- **Modos de riesgo (PR #31):** la API y `train.py --mode` soportan `peleas`,
  `interior` y `exterior`. Interior y exterior se entrenaron con 78 videos de
  ASHEN (Robbery + Assault anotados y normales); datos, decisiones y comandos
  en `data/ashen/`. Test: interior 75,8 % (62 clips de 18 videos); exterior
  (13 clips de 4 videos) no tiene cifra: es inconcluso. Los normales de ASHEN
  son todos 320x240 y más livianos que los de riesgo (sesgo de selección). Ver
  `docs/informe.md` §5.4.
- **Predicciones por clip:** `artifacts/predicciones_<modelo>_test.csv` para
  los 3 modelos de peleas (400 clips) y los 2 modos; la matriz coincide con su
  JSON de métricas.

### Pendiente
- Exterior necesita más videos fuente para que sus métricas digan algo.
- Rehacer los normales de ASHEN con resolución y duración comparables a los de
  riesgo y volver a medir si los modos aprenden el estilo de imagen en vez del
  comportamiento (atajo).
- Grageda (PR #33, #34, #36): comparación 8/16/32 frames, regla de resolución y
  auditoría de una muestra de `data/ashen/videos.csv`.
- Decidir qué modelo usa la demo de peleas: hoy carga `mobilenet_lstm`, que es el
  de menor recall de Fight (0,62) de los tres.
- Comparación de **exactitud** entre 8, 16 y 32 frames: requiere entrenar con
  cada valor; los notebooks solo miden cobertura y costo.

### Hallazgos del EDA que afectan al modelo (medidos, ver notebook 02)
- **RWF-2000:** 5,0 s a 30 fps en todos los clips, `.avi`. Resolución muy
  variable (700 clips de 320x240, 628 de 1280x720, 31 de 1920x1080).
- **Atajos:** una regla de un solo umbral sobre metadatos separa las clases
  mejor que el azar. En Real Life: fps 81,3 % y resolución ~77 %. En RWF-2000:
  resolución ~75 %, bitrate ~68 %, y fps/duración 50 % (no delatan).
  Un modelo con buena exactitud no demuestra por sí solo que aprendió el
  comportamiento: comparar contra estas líneas base y revisar errores por
  resolución.
- **Fugas entre conjuntos:** los clips de RWF-2000 salen de ~961 videos fuente
  (prefijo del nombre `<id>_<n>.avi`) y ninguna fuente está en `train` y `val`
  a la vez. **Cualquier split nuevo o validación cruzada debe dividir por
  fuente, no por clip.** Real Life no trae split ni fuente.
- **Real Life:** 3 clips duran más de 30 s (`V_789.mp4`, `NV_992.mp4`,
  `V_398.mp4`); con muestreo uniforme quedan con frames muy separados.
  Mezcla deportes de contacto y tomas de transmisión, no solo vigilancia.

### Decisiones abiertas (las toma el equipo, no Claude)
1. ¿Se excluyen o se recortan los 3 clips largos de Real Life?
2. ¿Se confirma 16 frames? Los notebooks lo respaldan en costo y cobertura,
   pero no en exactitud.
3. ¿Cómo se parte Real Life en train/val/test y cómo se reportan los
   resultados por dataset (RWF-2000 y Real Life por separado)?
4. ~~¿Quién implementa `augment_frames`?~~ Resuelto: lo hizo Diego, según el
   plan (día 4).
5. Duración del segmento de análisis (el plan menciona 2 s y 3 s).
6. Versión de Python del equipo: `requirements.txt` fija `torch==2.3.1`
   (Python 3.10–3.12).

### Cómo trabajar con los datos y notebooks
- Poner los videos en `data/raw/rwf2000/` y `data/raw/real_life/` como indica
  `data/README.md` (nunca se commitean). Ejecutar el notebook 02 antes que el
  03: el 02 genera `data/processed/metadata_*.csv` que el 03 reutiliza.
- Los notebooks se suben **ejecutados** (con salidas). Antes de commitear,
  comprobar que las salidas no incluyan rutas absolutas de la máquina local.
- No afirmar métricas que no se hayan medido: las cifras del plan son
  estimaciones, no resultados del proyecto.

## Proyecto final individual: agente de IA (Lorgio)

Este repositorio es el **fork individual de Lorgio** (`Lorgio09/vigia-agente`),
no el del grupo. Todo lo anterior describe Vigía, el proyecto base del primer
parcial. Desde aquí, el trabajo es el proyecto final, que es **individual**:
un agente de IA que usa la API de Vigía como herramienta.

- **Base:** `ary10220/Security`, commit `0bd75` de `main` (remoto `upstream`).
  Lo anterior a ese commit es del grupo; lo posterior, de Lorgio.
- **Enunciado:** caso de uso, acceso desde la web, un LLM que decide entre
  pedir información, ejecutar una herramienta o responder, validación,
  límite de llamadas y registro. Al menos 2 patrones agénticos, 5 casos de
  prueba (válida con el modelo, otra ruta, incompleta, fuera de alcance,
  fallo del servicio), informe y defensa de 2 minutos.
- **Diseño:** `docs/agente/diseno.md`. Caso de uso: revisión de grabaciones.
  Patrones: Router y especialistas (7) y Human in the loop (9).
- **LLM:** `qwen2.5:7b`, local con Ollama (`http://localhost:11434`). Si la
  terminal no reconoce `ollama`: `$env:Path += ";$env:LOCALAPPDATA\Programs\Ollama"`.
- **Python:** se usa el `.venv` de `../Security` (la carpeta del repo del grupo).

### Estado (actualizar al avanzar)
- Hecho: diseño y etapa 2, herramientas (`agent/tools.py`, 15 tests en
  `tests/test_agent_tools.py`), probadas contra la API real.
- Modelos: Diego pasó `model_mobilenet_lstm.pt` (corrida GPU),
  `model_interior.pt` y `model_exterior.pt` (no se sabe si son de la corrida
  GPU: comprobarlo exige los videos de test de ASHEN). Van en `artifacts/`,
  nunca se commitean. Con ellos la API carga los tres modos y `analizar_video`
  funciona de punta a punta. Para la prueba de fallo del servicio basta con
  apagar la API.
- Hecho: etapa 3, el agente. `agent/llm.py` (Ollama con salida JSON por
  esquema, temperatura 0 y semilla 42), `agent/agent.py` (validación, router,
  especialistas con pedir_info/ejecutar/responder, pausa de aprobación y
  `resolve_approval`), `agent/__main__.py` (`python -m agent "..." --video x`),
  15 tests en `tests/test_agent.py` con un LLM falso. Los 5 escenarios del
  diseño se probaron con qwen2.5:7b y la API real (5–23 s cada uno).
- Hecho: etapa 4, registro. `agent/run_log.py` guarda cada ejecución en
  `logs/runs/<run_id>.json` (video por nombre y SHA-256, sin rutas locales).
  `approve_run` aplica la decisión humana leyendo la propuesta del registro y
  la anota como evento `decision_humana`. 7 tests en `tests/test_run_log.py`.
  `logs/` está en `.gitignore`.
- Hecho: etapa 5, web. `agent/server.py` es un servicio aparte (puerto 8001:
  `uvicorn agent.server:app --port 8001`) con `POST /agent`,
  `GET /agent/runs/{id}` y `POST /agent/runs/{id}/decision`; llama a la API
  de Vigía (8000) por HTTP, así el caso 5 se prueba apagando solo la API.
  8 tests en `tests/test_agent_server.py`. Frontend: pestaña
  `tabs/AsistenteTab.vue`, `composables/useAgent.js`, `lib/agent.js` (con
  `agent.test.js`) y `AGENT_URL` en `config.js`. `api/` no se tocó.
- Hecho: etapa 6, pruebas. `scripts/casos_agente.py` corre los 5 casos por
  HTTP contra el agente, comprueba ruta, estado y tipo de error, y guarda
  `docs/agente/pruebas/caso1..5.json`, `resultados.json` y `resultados.md`.
  Los 5 pasan (7 dic 2026). El caso 1 además compara los tramos con `/predict`
  directo y verifica el registro tras aprobar. El clip usado es de RWF-2000
  `train`: prueba el flujo, no la exactitud.
- Pendiente: probar la pestaña Asistente en el navegador (compila, pero nadie
  la abrió todavía) y sacar capturas de los 5 casos para el informe.
- Hecho: etapa 7, `docs/agente/informe.md` (base y autoría, caso de uso,
  diagrama mermaid, patrones, matriz, limitaciones, declaración de uso de IA)
  y sección del proyecto final al inicio de `README.md` (instalación y
  ejecución). El frontend compila (`npm run build`) y pasa `npm test`.
- Nota de historial: los cambios de etapa 6 en `diseno.md` y `CLAUDE.md`
  quedaron en `c697a` y `35f9c`, con mensajes de la etapa 5 (comandos
  repetidos). Ya estaban subidos; no se reescribió el historial.
- Hecho: etapa 8, guion de la defensa y preguntas probables, fuera del repo
  (`../Guion_defensa_agente.md`): es material de estudio, no se entrega.

### Fase MLOps (pedido del docente en clase, complemento)

**Qué es la entrega formal:** el enunciado escrito
(`../Enunciado_Parcial_Final_Agente_IA_Actualizado.pdf`, 5 dic 2026) pide el
**agente**, y la defensa dura como máximo 2 minutos con preguntas. Se defiende
el agente; MLOps es un complemento por si el docente pregunta.

En clase el docente pidió: entrenamiento del modelo, despliegue con Docker y
Kubernetes, trazabilidad en MLflow, un ejemplo de data drift y uno de concept
drift, y consumo con una UI sencilla. Decisiones de Lorgio: va en este fork
(rama `feat/mlops`, sale de `feat/agente-diseno`) y se entrena en CPU con un
subconjunto.

- **Datos:** copia parcial de RWF-2000 de Ariany en
  `../Security/data/raw/rwf2000_ariany` (1348 clips de train, 333 de val).
- **Dependencias:** `requirements-mlops.txt` (MLflow 2.22.5 y SQLAlchemy < 2.1,
  porque 2.1 rompe MLflow 2.22). Instaladas en `../Security/.venv`.
- **Hecho, M1:** `mlops/train.py` reutiliza `scripts/train_local_cpu.py` y
  registra en MLflow (`sqlite:///mlflow.db`, experimento y modelo
  `vigia-peleas`) parámetros, métricas por época, test, artefactos (matriz,
  curva, log, `particiones.csv` con hash), commit de git y `git_sucio`, y el
  modelo con firma. 4 tests en `tests/test_mlops_train.py`. Guarda fuera de
  `artifacts/model_*.pt` para no pisar el modelo GPU del agente. Una corrida
  de 300/100 clips tarda unos 15 min en CPU (~0,5 s por clip).
- **Ojo con los datos:** de los 1681 archivos de `rwf2000_ariany`, 1281 pesan
  0 bytes. Solo están los 400 clips que elige la semilla 42 (300 train, 100
  val), así que entrenamiento y test usan clips reales. Cualquier script que
  recorra todo `val/` tiene que saltar los vacíos.
- **Hecho, M1–M6 (7 dic 2026).** Resultados y cifras en
  `docs/mlops/resultados.md`. Registro: v1 `mobilenet_lstm` (64 %, desplegada),
  v2 `mobilenet_baseline` (66 %, `git_sucio=true`).
  - M2 `mlops/data_drift.py`: KS + PSI sobre 5 características, escenarios
    control / cámara nocturna / baja resolución (simulados). El PSI da > 0,2
    hasta en el control con 100 clips: decidir con KS.
  - M3 `mlops/concept_drift.py`: DDM sobre el flujo de 100 clips de val con
    cambio de etiqueta en el clip 50; warning en 51, drift en 79; KS no ve
    nada en las entradas.
  - M4 `mlops/export_model.py` (registro → `deploy/model/`), `deploy/api.Dockerfile`,
    `deploy/ui.Dockerfile`, `deploy/docker-compose.yml`, `.dockerignore`.
    `GET /model_info` en `api/main.py` (único cambio a la API del grupo).
  - M5 `deploy/k8s/vigia.yaml`: namespace `vigia`, API 2 réplicas con probes,
    UI NodePort 30080. Autorreparación probada borrando un pod.
  - M6 `deploy/ui/index.html`: página única, muestra la versión desplegada.
  - 17 tests en `tests/test_mlops_*.py`.
- **Hecho, M7:** `docs/mlops/informe.md` (pedido → implementación, diagrama,
  trazabilidad, drifts, despliegue, reproducción, limitaciones, uso de IA),
  sección MLOps en `README.md` y guion fuera del repo
  (`../Guion_defensa_mlops.md`).
- **Para la demo:** Docker Desktop encendido, `kubectl -n vigia get pods`,
  `mlflow ui --backend-store-uri sqlite:///mlflow.db`, UI en localhost:30080.
- Los commits los hace Lorgio: el docente evalúa el historial de autoría.