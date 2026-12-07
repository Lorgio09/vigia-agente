"""Prueba del agente desde la terminal, sin la web.

Uso (con la API de Vigia y Ollama encendidos):
    python -m agent "revisa este video" --video ruta/al/clip.avi
    python -m agent "que tan preciso es el modo interior?"

Si el agente propone un incidente, pregunta en la terminal si se aprueba,
se corrige o se rechaza: es la misma pausa que tendra la web.
"""

from __future__ import annotations

import argparse
import json

from agent.agent import ReviewAgent, approve_run
from agent.llm import OllamaChat
from agent.tools import ToolError, VigiaTools


def main() -> None:
    """Ejecuta una solicitud y, si hace falta, la aprobacion humana."""
    parser = argparse.ArgumentParser(description="Agente de revision de grabaciones")
    parser.add_argument("mensaje", help="lo que se le pide al agente")
    parser.add_argument("--video", help="ruta de un video .mp4, .avi o .mov")
    parser.add_argument("--eventos", action="store_true", help="mostrar cada paso")
    args = parser.parse_args()

    result = ReviewAgent(OllamaChat()).run(args.mensaje, args.video)
    if args.eventos:
        print(json.dumps(result.eventos, ensure_ascii=False, indent=2))
    print(f"[{result.estado} · ruta {result.ruta} · run {result.run_id}]")
    print(result.mensaje)
    print(f"Registro: logs/runs/{result.run_id}.json")

    # La decision se aplica sobre el registro guardado, como lo hara la web.
    pending = result.estado == "esperando_aprobacion"
    while pending:
        choice = input("\naprobar / corregir / rechazar > ").strip().lower()
        segments = None
        if choice == "corregir":
            # Formato: 2-4,6-8 (segundos de inicio y fin de cada tramo).
            text = input("tramos (ej. 2-4,6-8) > ")
            segments = [dict(zip(("inicio_s", "fin_s"), part.split("-")))
                        for part in text.split(",") if part.strip()]
        note = input("nota > ") if choice == "aprobar" else ""
        try:
            out = approve_run(result.run_id, choice, VigiaTools(), segments, note)
        except ToolError as exc:
            print(exc.user_message)
            continue
        print(out["mensaje"])
        pending = out["estado"] == "esperando_aprobacion"


if __name__ == "__main__":
    main()
