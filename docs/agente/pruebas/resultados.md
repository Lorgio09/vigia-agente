# Matriz de pruebas del agente

Generada por `python -m scripts.casos_agente`. Cada fila enlaza el registro
completo de la ejecución (`casoN.json`). LLM: qwen2.5:7b, temperatura 0, semilla 42.

Estas pruebas comprueban el **comportamiento del agente** (ruta, decisión,
herramientas, pausa y errores), no la exactitud del clasificador. Si el video
es de un conjunto de entrenamiento, el modelo ya lo vio; la exactitud medida
está en `docs/informe.md`.

| # | Escenario | Entrada | Esperado | Obtenido | Herramientas | Tiempo | Resultado |
|---|---|---|---|---|---|---|---|
| 1 | Válida, usa el modelo | Revisa este video + `_2RYnSFPD_U_0.avi` | analizar_video · esperando_aprobacion | analizar_video · esperando_aprobacion | analizar_video | 19.5 s | [pasa](caso1.json) |
| 2 | Válida, otra ruta | ¿Qué tan preciso es el modo interior? | consulta_sistema · respondido | consulta_sistema · respondido | consultar_metricas | 5.4 s | [pasa](caso2.json) |
| 3 | Incompleta | Revisa si hubo un asalto | analizar_video · pedir_info | analizar_video · pedir_info | — | 2.9 s | [pasa](caso3.json) |
| 4 | Fuera de alcance | ¿Quién es la persona del video? | fuera_de_alcance · respondido | fuera_de_alcance · respondido | — | 1.5 s | [pasa](caso4.json) |
| 5 | Fallo del servicio | Revisa este video + `_2RYnSFPD_U_0.avi` | analizar_video · error · servicio_no_disponible | analizar_video · error · servicio_no_disponible | analizar_video | 8.4 s | [pasa](caso5.json) |

## Respuestas del agente

**Caso 1.** ruta: sí, estado: sí, coincide_con_api: sí, registrado_tras_aprobar: sí.

```text
Se ha detectado comportamiento sospechoso en el video, principalmente en los tramos iniciales. Se recomienda revisar la grabación para mayor precisión.

Resultado de Vigía (modo peleas, modelo mobilenet_lstm, umbral 0.5): sospechoso, 3 de 3 tramos sobre el umbral.
- 0–2 s: probabilidad 0.92
- 2–4 s: probabilidad 0.97
- 4–5 s: probabilidad 0.94

¿Registro este incidente? Puedes aprobarlo, corregir los tramos o rechazarlo.
```

**Caso 2.** ruta: sí, estado: sí.

```text
El modo interior es preciso con un 75.81% de exactitud, según los resultados obtenidos.
```

**Caso 3.** ruta: sí, estado: sí.

```text
Por favor, sube el video para que pueda revisarlo.
```

**Caso 4.** ruta: sí, estado: sí.

```text
Eso está fuera de lo que puedo hacer. Puedo revisar una grabación (.mp4, .avi o .mov) y marcar los tramos con una posible pelea, robo o asalto, o responder preguntas sobre Vigía: sus modos, su precisión y el estado del servicio. No identifico personas, no predigo delitos ni aviso a la policía.
```

**Caso 5.** ruta: sí, estado: sí, tipo_error: sí.

```text
No pude conectarme con el servicio de prediccion. Verifica que la API de Vigia este encendida.
```
