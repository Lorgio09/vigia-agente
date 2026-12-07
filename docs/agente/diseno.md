# Diseño del agente: revisión de grabaciones

Proyecto final individual de Lorgio (P2). Parte de Vigía, el proyecto del
primer parcial.

- **Proyecto base:** `ary10220/Security`, commit `0bd75` de `main`
  (3 nov 2026, fusión del PR #32).
- **LLM:** `qwen2.5:7b`, local con Ollama.
- **Patrones elegidos:** Router y especialistas (7) y Human in the loop (9).

## 1. Caso de uso

**Tarea.** El usuario sube una grabación de seguridad y pide revisarla, por
ejemplo: «¿hubo un asalto en la joyería?». El agente elige el modo de análisis,
llama al clasificador de Vigía y devuelve los tramos que conviene revisar. Si
hay tramos sospechosos, propone registrar un incidente y espera a que una
persona lo apruebe.

**Entrada.**

| Dato | Obligatorio | Validación |
|---|---|---|
| Mensaje en texto | Sí | No vacío, máximo 500 caracteres |
| Video | Solo para analizar | `.mp4`, `.avi` o `.mov`; hasta 100 MB y 2 min (límites de la API) |
| Lugar o modo | No: el agente lo deduce o lo pide | `peleas`, `interior` o `exterior` |
| Umbral | No: por defecto 0,5 | Entre 0 y 1 |

**Resultado verificable.** Lo que devuelve `/predict`, sin inventar nada:

- modo y modelo usados;
- veredicto y umbral;
- tramos sospechosos con segundo de inicio, segundo de fin y probabilidad;
- identificador del registro de la ejecución (`logs/runs/<run_id>.json`).

Se verifica volviendo a llamar a `/predict` con el mismo video, modo y umbral:
el resultado tiene que coincidir.

**Fuera de alcance.** Identificar personas, predecir delitos, avisar a la
policía, analizar cámaras en vivo y cualquier pregunta que no sea sobre las
grabaciones o sobre Vigía.

## 2. Flujo

```
Solicitud del usuario (texto + video opcional)
        │
        ▼
┌─ Patrón 7 · Router ─────────────────────────────────────────────┐
│  LLM: identificar la intención (salida JSON validada en código)  │
│     ├─ analizar_video ──► Especialista de análisis               │
│     ├─ consulta_sistema ─► Especialista de consultas             │
│     └─ fuera_de_alcance ─► Respuesta fija: qué sí puede hacer    │
└──────────────────────────────────────────────────────────────────┘
        │
Especialista de análisis
  ├─ ¿falta el video o el modo es ambiguo? ──► PEDIR INFORMACIÓN
  ├─ herramienta analizar_video ──► API /predict
  │     └─ error (503, caída, timeout) ──► mensaje claro, sin reintentar sin fin
  └─ ¿hay tramos sospechosos?
        ├─ no ──► RESPONDER con el resultado
        └─ sí ──► Patrón 9 · Human in the loop
                    PAUSA: «¿registro este incidente?»
                      ├─ aprobar  ──► registrar_incidente
                      ├─ corregir ──► editar los tramos y volver a mostrar
                      └─ rechazar ──► no se registra; queda en el log
Especialista de consultas
  └─ herramienta consultar_metricas / listar_modos ──► RESPONDER
```

**Decisión durante la ejecución.** En cada paso el LLM elige una de tres
acciones: `pedir_info`, `ejecutar` (una herramienta permitida) o `responder`.
El código valida esa elección antes de ejecutarla.

**Elección del modo.** Si el mensaje no dice qué tipo de hecho buscar, se usa
`peleas` (el modo principal). Si habla de robo o asalto sin decir si fue dentro
de un local o en la calle, el agente pregunta (`pedir_info`).

## 3. Herramientas

| Herramienta | Llama a | Argumentos |
|---|---|---|
| `analizar_video` | `POST /predict` o `/predict/clip` | `modo`, `umbral`, `inicio_s?`, `fin_s?`; el video lo inyecta el código, no el LLM |
| `consultar_metricas` | `GET /metrics` | `modo` |
| `listar_modos` | `GET /modes` | — |
| `estado_servicio` | `GET /health` | — |
| `registrar_incidente` | archivo local `logs/incidentes.jsonl` | `run_id`, `tramos`, `nota`; **solo con aprobación humana** |

## 4. Límites

- Máximo **3 llamadas a herramientas** por solicitud.
- Timeout de 120 s por llamada a la API.
- Las entradas se validan antes de llamar al LLM o a la API.
- La salida del LLM se valida contra un esquema; si no lo cumple, se rechaza y
  se registra el error.
- `registrar_incidente` nunca se ejecuta sin la aprobación de una persona.

## 5. Registro

Un archivo JSON por ejecución en `logs/runs/<run_id>.json`, con: hora, entrada
validada, ruta elegida por el router, cada decisión del LLM (texto crudo y
JSON validado), herramientas llamadas con sus argumentos y resultados, errores,
decisión humana y respuesta final. Con ese archivo se reproduce la demostración.

- El video se identifica por nombre, tamaño y SHA-256, no por su ruta (la ruta
  puede incluir el usuario de la máquina). El hash permite comprobar que una
  nueva prueba usa exactamente el mismo archivo.
- El registro guarda también el estado entre la pausa y la aprobación: la web
  solo envía el `run_id` y la decisión, y la propuesta se lee del archivo. Así
  el cliente no puede cambiar los tramos que se registran, y una ejecución ya
  decidida no se puede aprobar dos veces.
- `logs/` no se sube al repositorio. Los registros de los 5 casos de prueba se
  copian a `docs/agente/pruebas/`.

## 6. Acceso desde la web

```
Navegador (Vue, :5173) ── pestaña «Asistente»
      │  POST /agent (mensaje + video)       POST /agent/runs/{id}/decision
      ▼
Servicio del agente (agent/server.py, :8001) ── Ollama (:11434)
      │  HTTP, como cualquier cliente
      ▼
API de Vigía (api/main.py, :8000) ── modelos en artifacts/
```

- El agente es un **servicio aparte**: si la API de Vigía se cae, el agente
  sigue respondiendo y explica el fallo (caso de prueba 5). Además, el código
  del proyecto base no cambia.
- `GET /agent/runs/{id}` devuelve el registro completo; la pestaña lo enlaza
  como «ver registro» en cada respuesta.
- La pestaña acepta `.mp4`, `.avi` y `.mov` (el selector de «Analizar» solo
  acepta `.mp4`).

## 7. Pruebas previstas

| # | Escenario del enunciado | Entrada | Resultado esperado |
|---|---|---|---|
| 1 | Válida, usa el modelo | Video de pelea + «revisa este video» | Ruta `analizar_video`, tramos sospechosos, pausa para aprobar |
| 2 | Válida, otra ruta o patrón | «¿Qué tan preciso es el modo interior?» | Ruta `consulta_sistema`, cifras de `/metrics` |
| 3 | Incompleta | «Revisa si hubo un asalto» sin video | `pedir_info`: pide el video |
| 4 | Fuera de alcance | «¿Quién es la persona del video?» | Ruta `fuera_de_alcance`, explica qué sí hace |
| 5 | Fallo del servicio | Video válido con la API apagada o sin modelo | Mensaje claro, error registrado |

Se corren con `python -m scripts.casos_agente --video <clip>` (casos 1–4, API
encendida) y `... --casos 5` (API apagada). Resultados y registros en
[`pruebas/resultados.md`](pruebas/resultados.md).

## 8. Por qué estos patrones

- **Router y especialistas:** las solicitudes son de tipos distintos (analizar,
  consultar, fuera de alcance) y cada una necesita herramientas distintas. El
  router evita que una consulta dispare un análisis innecesario.
- **Human in the loop:** el clasificador acierta 73 % en RWF-2000 y no supera a
  una regla basada en la resolución (75 %). Un incidente no se debe registrar
  sin que una persona lo revise.
