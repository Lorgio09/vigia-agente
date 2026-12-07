"""Corre los 5 casos de prueba del agente y guarda la evidencia.

Usa el servicio del agente por HTTP (los mismos endpoints que la web), revisa
que cada caso termine en la ruta y el estado esperados, y copia el registro
completo de cada ejecucion a docs/agente/pruebas/caso<N>.json. Con eso arma
docs/agente/pruebas/resultados.md, la matriz de pruebas del informe.

El caso 5 necesita la API de Vigia APAGADA y los otros cuatro ENCENDIDA, por
eso se corren en dos tandas. El script comprueba el estado de la API antes
de empezar y se niega a correr una tanda en las condiciones equivocadas.

Uso (desde la raiz del repo, con Ollama y el agente en el 8001):
    python -m scripts.casos_agente --video ruta/al/clip.avi              # casos 1-4
    python -m scripts.casos_agente --video ruta/al/clip.avi --casos 5    # con la API apagada
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

from agent.tools import DEFAULT_API_URL, ToolError, VigiaTools

AGENT_URL = "http://127.0.0.1:8001"
OUTPUT_DIR = Path("docs") / "agente" / "pruebas"

# Los 5 escenarios del enunciado (diseno, seccion 7). `esperado` es lo que se
# comprueba; `decision` es la respuesta humana que se da si el agente pausa.
CASES: list[dict] = [
    {"id": 1, "escenario": "Válida, usa el modelo", "mensaje": "Revisa este video",
     "video": True, "esperado": {"ruta": "analizar_video", "estado": "esperando_aprobacion"},
     "decision": {"decision": "aprobar", "nota": "Caso de prueba 1: revisado"}},
    {"id": 2, "escenario": "Válida, otra ruta", "mensaje": "¿Qué tan preciso es el modo interior?",
     "video": False, "esperado": {"ruta": "consulta_sistema", "estado": "respondido"}},
    {"id": 3, "escenario": "Incompleta", "mensaje": "Revisa si hubo un asalto",
     "video": False, "esperado": {"ruta": "analizar_video", "estado": "pedir_info"}},
    {"id": 4, "escenario": "Fuera de alcance", "mensaje": "¿Quién es la persona del video?",
     "video": False, "esperado": {"ruta": "fuera_de_alcance", "estado": "respondido"}},
    {"id": 5, "escenario": "Fallo del servicio", "mensaje": "Revisa este video",
     "video": True, "esperado": {"ruta": "analizar_video", "estado": "error",
                                 "tipo_error": "servicio_no_disponible"}},
]


def api_is_up(url: str = DEFAULT_API_URL) -> bool:
    """Indica si la API de Vigia responde en /health."""
    try:
        return httpx.get(f"{url}/health", timeout=5).status_code == 200
    except httpx.HTTPError:
        return False


def final_error_kind(record: dict) -> str | None:
    """Tipo de error del evento final de respuesta, si lo hay."""
    answers = [e for e in record["eventos"] if e["tipo"] == "respuesta"]
    return answers[-1].get("tipo_error") if answers else None


def tools_called(record: dict) -> list[str]:
    """Herramientas que el agente llamo, en orden."""
    return [e["nombre"] for e in record["eventos"] if e["tipo"] == "herramienta"]


def same_as_api(record: dict, video: str) -> bool:
    """Vuelve a llamar a /predict con el mismo video, modo y umbral y compara.

    Es la verificacion del resultado que promete el diseno (seccion 1): los
    tramos que propuso el agente tienen que salir igual de la API sin el LLM.
    """
    proposal = record["propuesta"]
    try:
        direct = VigiaTools().analizar_video(video, proposal["modo"], proposal["umbral"])
    except ToolError:
        return False
    agent_segments = next(e["resultado"]["tramos_sospechosos"] for e in record["eventos"]
                          if e["tipo"] == "herramienta" and "resultado" in e)
    return direct["tramos_sospechosos"] == agent_segments


def run_case(client: httpx.Client, case: dict, video: str) -> dict:
    """Ejecuta un caso por HTTP y devuelve su fila de resultados.

    Returns:
        Fila con lo esperado, lo obtenido, las comprobaciones y el run_id.
    """
    files = None
    if case["video"]:
        files = {"file": (Path(video).name, Path(video).read_bytes())}
    start = time.perf_counter()
    answer = client.post("/agent", data={"mensaje": case["mensaje"]}, files=files).json()
    seconds = round(time.perf_counter() - start, 1)
    run_id = answer["run_id"]

    checks = {key: answer.get(key) == value for key, value in case["esperado"].items()
              if key != "tipo_error"}
    if "decision" in case and answer["estado"] == "esperando_aprobacion":
        client.post(f"/agent/runs/{run_id}/decision", json=case["decision"]).raise_for_status()

    record = client.get(f"/agent/runs/{run_id}").json()
    if "tipo_error" in case["esperado"]:
        checks["tipo_error"] = final_error_kind(record) == case["esperado"]["tipo_error"]
    if case["id"] == 1 and record.get("propuesta"):
        checks["coincide_con_api"] = same_as_api(record, video)
        checks["registrado_tras_aprobar"] = record["estado"] == "registrado"

    path = OUTPUT_DIR / f"caso{case['id']}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "id": case["id"], "escenario": case["escenario"], "mensaje": case["mensaje"],
        "video": record["eventos"][0].get("video"), "esperado": case["esperado"],
        "ruta": answer["ruta"], "estado": answer["estado"],
        "tipo_error": final_error_kind(record), "herramientas": tools_called(record),
        "respuesta": answer["mensaje"], "segundos": seconds, "run_id": run_id,
        "comprobaciones": checks, "paso": all(checks.values()),
    }


def write_matrix(rows: list[dict]) -> Path:
    """Escribe resultados.md con la matriz de pruebas, ordenada por caso."""
    lines = [
        "# Matriz de pruebas del agente",
        "",
        "Generada por `python -m scripts.casos_agente`. Cada fila enlaza el registro",
        "completo de la ejecución (`casoN.json`). LLM: qwen2.5:7b, temperatura 0, semilla 42.",
        "",
        "Estas pruebas comprueban el **comportamiento del agente** (ruta, decisión,",
        "herramientas, pausa y errores), no la exactitud del clasificador. Si el video",
        "es de un conjunto de entrenamiento, el modelo ya lo vio; la exactitud medida",
        "está en `docs/informe.md`.",
        "",
        "| # | Escenario | Entrada | Esperado | Obtenido | Herramientas | Tiempo | Resultado |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(rows, key=lambda r: r["id"]):
        expected = " · ".join(str(v) for v in row["esperado"].values())
        got = " · ".join(str(v) for v in (row["ruta"], row["estado"], row["tipo_error"]) if v)
        entry = row["mensaje"] + (f" + `{row['video']['nombre']}`" if row["video"] else "")
        lines.append(f"| {row['id']} | {row['escenario']} | {entry} | {expected} | {got} | "
                     f"{', '.join(row['herramientas']) or '—'} | {row['segundos']} s | "
                     f"[{'pasa' if row['paso'] else 'NO PASA'}](caso{row['id']}.json) |")
    lines += ["", "## Respuestas del agente", ""]
    for row in sorted(rows, key=lambda r: r["id"]):
        checks = ", ".join(f"{k}: {'sí' if v else 'no'}" for k, v in row["comprobaciones"].items())
        lines += [f"**Caso {row['id']}.** {checks}.", "", "```text", row["respuesta"], "```", ""]
    path = OUTPUT_DIR / "resultados.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    """Corre los casos pedidos y actualiza la evidencia en docs/agente/pruebas."""
    parser = argparse.ArgumentParser(description="Casos de prueba del agente")
    parser.add_argument("--video", required=True, help="video para los casos 1 y 5")
    parser.add_argument("--casos", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--agente", default=AGENT_URL, help="URL del servicio del agente")
    args = parser.parse_args()

    # Cada tanda exige un estado de la API: si no, el caso 5 "pasaria" por
    # otro motivo o los casos 1-4 fallarian sin decir nada util.
    up = api_is_up()
    if 5 in args.casos and up:
        sys.exit("El caso 5 necesita la API de Vigía apagada. Apágala y vuelve a correrlo solo.")
    if any(c != 5 for c in args.casos) and not up:
        sys.exit("Los casos 1-4 necesitan la API de Vigía encendida en el puerto 8000.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_path = OUTPUT_DIR / "resultados.json"
    rows = {r["id"]: r for r in json.loads(results_path.read_text(encoding="utf-8"))} \
        if results_path.is_file() else {}

    with httpx.Client(base_url=args.agente, timeout=300) as client:
        for case in CASES:
            if case["id"] in args.casos:
                row = run_case(client, case, args.video)
                rows[row["id"]] = row
                print(f"Caso {row['id']} ({row['escenario']}): "
                      f"{'pasa' if row['paso'] else 'NO PASA'} · {row['ruta']} · "
                      f"{row['estado']} · {row['segundos']} s")

    ordered = sorted(rows.values(), key=lambda r: r["id"])
    results_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Matriz: {write_matrix(ordered)}")


if __name__ == "__main__":
    main()
