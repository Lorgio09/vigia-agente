"""Registro de ejecuciones: un archivo JSON por solicitud en logs/runs/.

Cada archivo guarda la entrada, la ruta del router, cada decision del LLM
(texto crudo y JSON validado), las herramientas con sus argumentos y
resultados, los errores, la decision humana y la respuesta final. Con el se
reconstruye y se verifica cada caso de prueba del informe.

El registro tambien es el estado del agente entre la pausa y la aprobacion:
la web solo envia el run_id, y la propuesta se lee de aca. Asi el navegador
no puede cambiar los tramos que se registran.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from agent.tools import ToolError

RUNS_DIR = Path("logs") / "runs"

# Formato de new_run_id: 20261207-095729-c4fac9. Validarlo evita que un
# run_id como "../../algo" lea o escriba fuera de logs/runs.
RUN_ID_PATTERN = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


def run_path(run_id: str, runs_dir: Path = RUNS_DIR) -> Path:
    """Devuelve la ruta del archivo de una ejecucion.

    Raises:
        ToolError: si el run_id no tiene el formato esperado.
    """
    if not isinstance(run_id, str) or not RUN_ID_PATTERN.match(run_id):
        raise ToolError("entrada_invalida", "Identificador de ejecución no válido.")
    return Path(runs_dir) / f"{run_id}.json"


def save_run(record: dict, runs_dir: Path = RUNS_DIR) -> Path:
    """Guarda (o reemplaza) el registro de una ejecucion.

    Se escribe primero un archivo temporal y despues se renombra: si el
    proceso se corta a mitad, no queda un JSON a medio escribir.

    Args:
        record: el AgentResult convertido a dict.
        runs_dir: carpeta de los registros.

    Returns:
        La ruta del archivo guardado.
    """
    path = run_path(record["run_id"], runs_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return path


def load_run(run_id: str, runs_dir: Path = RUNS_DIR) -> dict:
    """Lee el registro de una ejecucion.

    Raises:
        ToolError: si el run_id no es valido o no existe el registro.
    """
    path = run_path(run_id, runs_dir)
    if not path.is_file():
        raise ToolError("no_encontrado", f"No existe la ejecución {run_id}.")
    return json.loads(path.read_text(encoding="utf-8"))
