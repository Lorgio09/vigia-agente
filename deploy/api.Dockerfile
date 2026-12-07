# Imagen de la API de Vigia con el modelo exportado desde MLflow.
#
# Antes de construir: python -m mlops.export_model --version <N>
# Construir (desde la raiz del repo):
#   docker build -f deploy/api.Dockerfile -t vigia-api:v1 .

# Misma version de Python que el entorno donde se entreno (3.12).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# torch desde el indice de CPU: el de PyPI trae CUDA y suma ~2 GB que en un
# servidor sin GPU no se usan. Va en su propia capa: cambia poco y asi Docker
# la reutiliza entre builds.
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        torch==2.3.1 torchvision==0.18.1

COPY deploy/requirements-api.txt .
RUN pip install -r requirements-api.txt

# Solo el codigo que usa la API y el modelo exportado (ver .dockerignore).
COPY src/ src/
COPY api/ api/
COPY deploy/model/ artifacts/

# Sin root: si alguien explota la API, no es administrador del contenedor.
RUN useradd --create-home vigia && chown -R vigia /app
USER vigia

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
