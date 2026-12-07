# Informe: agente de revisión de grabaciones sobre Vigía

**Proyecto final individual.** Lorgio (P2), Tópicos y Programación
Avanzada, UAGRM, semestre II-2026.
**Repositorio:** `Lorgio09/vigia-agente`, rama `feat/agente-diseno`.

## 1. Proyecto base y autoría

- **Base:** Vigía, proyecto grupal del primer parcial (`ary10220/Security`),
  commit `0bd7507` de `main`, del 3 nov 2026 (fusión del PR #32). Vigía
  clasifica tramos de 2 s de video como normales o sospechosos con
  MobileNetV2 + BiLSTM y los expone en una API FastAPI.
- **Lo que es del proyecto final:** todo lo posterior a `0bd7507`. Se lista con
  `git log --oneline 0bd7507..HEAD`. Todos esos commits son de `Lorgio09`.
- **Archivos nuevos:** `agent/` (agente, LLM, herramientas, registro y
  servicio web), `scripts/casos_agente.py`, `tests/test_agent*.py`,
  `tests/test_run_log.py`, `frontend/src/tabs/AsistenteTab.vue`,
  `frontend/src/composables/useAgent.js`, `frontend/src/lib/agent.js` y
  `docs/agente/`.
- **Archivos del grupo modificados:** `frontend/src/App.vue` (agrega la
  pestaña), `frontend/src/config.js` (`AGENT_URL`), `.gitignore` (`logs/`) y
  `CLAUDE.md` (sección del proyecto final). La API (`api/`), el modelo y el
  preprocesamiento no se cambiaron.

## 2. Caso de uso

Una persona sube una grabación de seguridad y pide revisarla («¿hubo una pelea
en este video?»). El agente elige el modo de análisis, llama al clasificador de
Vigía y devuelve los tramos que conviene mirar. Si encuentra tramos
sospechosos, propone registrar un incidente y espera la decisión de una persona.
También responde preguntas sobre Vigía (precisión, modos, estado del servicio).

- **Entrada:** mensaje (1–500 caracteres) y, para analizar, un video `.mp4`,
  `.avi` o `.mov` de hasta 100 MB y 2 min.
- **Resultado verificable:** modo, modelo, umbral, veredicto y tramos con
  inicio, fin y probabilidad, todo copiado de la respuesta de `/predict`, más
  el `run_id` del registro. Volver a llamar a `/predict` con el mismo video,
  modo y umbral da los mismos tramos (lo comprueba el caso de prueba 1).
- **Fuera de alcance:** identificar personas, predecir delitos, avisar a la
  policía, cámaras en vivo y temas ajenos a Vigía.

Detalle completo en [`diseno.md`](diseno.md).

## 3. Arquitectura

```mermaid
flowchart TD
    U[Navegador: pestaña Asistente] -->|POST /agent| S[Servicio del agente :8001]
    S --> V{Validación de entrada}
    V -->|no válida| E[Respuesta de error + registro]
    V --> R["Router (LLM qwen2.5:7b)<br/>JSON validado en código"]
    R -->|fuera_de_alcance| F[Respuesta fija: qué sí puede hacer]
    R -->|consulta_sistema| C["Especialista de consultas<br/>consultar_metricas · listar_modos · estado_servicio"]
    R -->|analizar_video| A["Especialista de análisis<br/>analizar_video"]
    C & A -->|"cada paso: pedir_info · ejecutar · responder<br/>máx. 3 herramientas"| T[Herramientas]
    T -->|HTTP| API[API de Vigía :8000<br/>/predict · /metrics · /modes · /health]
    A -->|tramos sospechosos| H["Pausa: esperando_aprobacion"]
    H -->|POST /agent/runs/id/decision| D{Persona}
    D -->|aprobar| I[logs/incidentes.jsonl]
    D -->|corregir| H
    D -->|rechazar| N[No se registra]
    S -.-> L[(logs/runs/run_id.json)]
```

- **LLM local:** `qwen2.5:7b` con Ollama, temperatura 0 y semilla 42 para que
  las pruebas se puedan repetir. Cada respuesta del LLM se pide como JSON con
  un esquema y el código la valida antes de usarla; si no cumple, se reintenta
  una vez y después se devuelve un error claro.
- **Servicio aparte:** el agente corre en su propio proceso y usa la API de
  Vigía por HTTP, como cualquier cliente. Por eso, si la API se cae, el agente
  sigue respondiendo y explica el problema.
- **Límites:** 3 llamadas a herramientas por solicitud, 4 decisiones del
  especialista, 120 s de espera por llamada a la API y al LLM.
- **Registro:** un JSON por ejecución con la entrada (el video se guarda por
  nombre, tamaño y SHA-256, no por ruta), la respuesta cruda y validada de cada
  decisión del LLM, las herramientas con argumentos y resultados, los errores,
  las decisiones humanas y la respuesta final.

## 4. Patrones agénticos

**Router y especialistas.** Las solicitudes son de tres tipos y cada uno
necesita herramientas distintas. El router (una llamada al LLM) elige la ruta y
cada especialista solo ve y solo puede ejecutar sus herramientas: el código
rechaza, por ejemplo, que el especialista de consultas pida `analizar_video`.
Así una pregunta sobre precisión nunca dispara un análisis de video, y lo fuera
de alcance se contesta sin llamar a ninguna herramienta.

**Human in the loop.** El clasificador acierta 73 % en el test de RWF-2000, y
una regla que solo mira la resolución del video acierta 75 % en los mismos
clips (`docs/informe.md` §5.2). Con esa precisión, registrar un incidente sin
que una persona mire la grabación no es aceptable. Por eso el agente propone y
la persona decide: aprobar, corregir los tramos o rechazar. La herramienta
`registrar_incidente` no está entre las que el LLM puede pedir, la propuesta
se lee del registro del servidor (el navegador no puede cambiar los tramos) y
una ejecución ya decidida no se puede decidir otra vez.

## 5. Pruebas

Los 5 escenarios del enunciado se corren con `scripts/casos_agente.py`, que usa
los mismos endpoints que la web y guarda cada registro en
[`pruebas/`](pruebas/resultados.md). Resultado del 7 dic 2026:

| # | Escenario | Entrada | Esperado | Obtenido | Tiempo |
|---|---|---|---|---|---|
| 1 | Válida, usa el modelo | «Revisa este video» + clip de pelea | análisis, pausa para aprobar | análisis, 3 tramos (0,92 / 0,97 / 0,94), aprobado y registrado | 19,5 s |
| 2 | Válida, otra ruta | «¿Qué tan preciso es el modo interior?» | consulta con cifras de `/metrics` | consulta, 75,81 % | 5,4 s |
| 3 | Incompleta | «Revisa si hubo un asalto», sin video | pedir información | pide el video | 2,9 s |
| 4 | Fuera de alcance | «¿Quién es la persona del video?» | fuera de alcance | explica qué sí hace, sin herramientas | 1,5 s |
| 5 | Fallo del servicio | Clip de pelea con la API apagada | error claro y registrado | «No pude conectarme con el servicio de predicción…» | 8,4 s |

Los 5 pasan. Además hay pruebas automáticas que no dependen de Ollama ni de la
API (un LLM falso con respuestas fijas y una API simulada): 45 en Python
(`pytest tests/test_agent_tools.py tests/test_agent.py tests/test_run_log.py
tests/test_agent_server.py`) y 3 en el frontend (`npm test`).

## 6. Limitaciones

- **El texto del LLM puede ser impreciso.** En el caso 1 dijo
  «principalmente en los tramos iniciales» cuando los tres tramos superan el
  umbral. Por eso las cifras de la respuesta las escribe el código a partir de
  la API, no el LLM.
- **Las pruebas miden el agente, no el clasificador.** El clip del caso 1 es
  de la partición de entrenamiento de RWF-2000. La exactitud del modelo está
  medida aparte y no supera a la regla de resolución.
- **Modos interior y exterior:** sus pesos llegaron de la carpeta general de
  artefactos del grupo y no se pudo confirmar que sean los de la corrida GPU
  publicada (haría falta el test de ASHEN). Exterior se evaluó con 13 clips: su
  cifra no es concluyente.
- **Sin memoria entre mensajes:** si el agente pide el video, hay que volver a
  enviar el pedido con el archivo.
- **Tiempo:** 2–20 s por solicitud con una RTX 3060 Laptop; la primera llamada
  tarda más porque Ollama carga el modelo.

## 7. Declaración de uso de IA

- **Claude Code (Claude Opus 5.5, Anthropic)** se usó como asistente de
  programación durante todo el proyecto final. Redactó la mayor parte del
  código de `agent/`, los tests, el script de pruebas, la pestaña del frontend
  y los borradores de `diseno.md` y de este informe.
- **Decisiones mías:** el caso de uso (revisión de grabaciones), los dos
  patrones, usar un LLM local con Ollama, trabajar en un fork propio y qué
  entra en cada commit. Revisé y probé cada etapa antes de commitearla, y
  cada commit lo hice yo.
- **Verificación:** todo lo que se afirma aquí se midió: las pruebas
  automáticas y los 5 casos se corrieron contra Ollama y la API reales, y la
  evidencia está en `docs/agente/pruebas/`.
- **qwen2.5:7b** no se usó para escribir el proyecto: es un componente del
  agente (router y especialistas).
