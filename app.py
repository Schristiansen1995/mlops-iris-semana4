"""
API de clasificación de flores Iris.

El modelo se carga desde MLflow usando el RUN_ID del entrenamiento.
Configuración por variables de entorno:

    MLFLOW_TRACKING_URI       Servidor de MLflow (por defecto, la base sqlite local).
    MLFLOW_RUN_ID             Run ID del entrenamiento que se va a servir (obligatorio).
    MLFLOW_MODEL_ARTIFACT     Nombre del artefacto del modelo (por defecto, iris_model).
    LOW_CONFIDENCE_THRESHOLD  Umbral para marcar predicciones de baja confianza (por defecto, 0.60).
    LOG_LEVEL                 Nivel de los logs: DEBUG, INFO, WARNING o ERROR (por defecto, INFO).
"""

import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from mlflow import MlflowClient
from pydantic import BaseModel, ConfigDict, Field


BASE_DIR = Path(__file__).resolve().parent

# Base de datos local donde están registrados los experimentos.
DEFAULT_TRACKING_URI = (
    f"sqlite:///{(BASE_DIR / 'mlflow.db').resolve().as_posix()}"
)

# La configuración puede recibirse desde variables de entorno.
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    DEFAULT_TRACKING_URI,
)

RUN_ID = os.getenv(
    "MLFLOW_RUN_ID",
    "",
).strip()

MODEL_ARTIFACT_PATH = os.getenv(
    "MLFLOW_MODEL_ARTIFACT",
    "iris_model",
)

# Las predicciones por debajo de este valor se marcan en los logs.
LOW_CONFIDENCE_THRESHOLD = float(
    os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.60")
)

SPECIES_NAMES = {
    0: "setosa",
    1: "versicolor",
    2: "virginica",
}

FEATURE_NAMES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

# El modelo se cargará una sola vez al iniciar la API.
model: Any = None

# Metadatos del run de MLflow, se leen una vez al iniciar la API.
model_metadata: dict[str, Any] = {}


# =========================================================
# LOGS ESTRUCTURADOS (JSON)
# =========================================================

class JsonFormatter(logging.Formatter):
    """Convierte cada evento de log en una línea JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "event": record.getMessage(),
        }

        payload.update(getattr(record, "event_data", {}))

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, ensure_ascii=False, default=str)


def create_logger() -> logging.Logger:
    logger = logging.getLogger("iris_api")
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    logger.propagate = False

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)

    return logger


logger = create_logger()


# =========================================================
# CONTRATOS DE ENTRADA Y SALIDA
# =========================================================

class IrisInput(BaseModel):
    """
    Contrato estricto de entrada para la inferencia.

    Las peticiones deben incluir exactamente los cuatro campos
    definidos, con valores numéricos y dentro de los rangos
    permitidos.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    sepal_length: float = Field(
        ge=4.0,
        le=8.0,
        description="Longitud del sépalo en centímetros.",
        examples=[5.1],
    )

    sepal_width: float = Field(
        ge=2.0,
        le=4.5,
        description="Ancho del sépalo en centímetros.",
        examples=[3.5],
    )

    petal_length: float = Field(
        ge=1.0,
        le=7.0,
        description="Longitud del pétalo en centímetros.",
        examples=[1.4],
    )

    petal_width: float = Field(
        ge=0.1,
        le=2.5,
        description="Ancho del pétalo en centímetros.",
        examples=[0.2],
    )


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_status: str
    model_name: str
    run_id: str
    tracking_uri: str


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_uri: str
    run_id: str
    tracking_uri: str
    experiment_id: str | None
    run_status: str | None
    artifact_path: str
    feature_names: list[str]
    target_classes: dict[str, str]
    input_ranges: dict[str, dict[str, float]]
    params: dict[str, str]
    metrics: dict[str, float]
    loaded_at: str


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    prediction: str
    class_id: int
    confidence: float | None
    model_run_id: str
    process_time_ms: float


# =========================================================
# CARGA DEL MODELO DESDE MLFLOW
# =========================================================

def load_mlflow_model() -> Any:
    """Carga desde MLflow el modelo asociado al RUN_ID."""

    if not RUN_ID:
        raise RuntimeError(
            "No se definió la variable MLFLOW_RUN_ID. "
            "Configure el RUN_ID antes de iniciar la API."
        )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    model_uri = f"runs:/{RUN_ID}/{MODEL_ARTIFACT_PATH}"

    try:
        return mlflow.sklearn.load_model(model_uri)

    except Exception as error:
        logger.error(
            "model_load_failed",
            extra={
                "event_data": {
                    "model_uri": model_uri,
                    "tracking_uri": MLFLOW_TRACKING_URI,
                    "error": str(error),
                }
            },
        )

        raise RuntimeError(
            "No fue posible cargar el modelo desde MLflow. "
            "Verifique el RUN_ID, el tracking URI y el nombre "
            f"del artefacto '{MODEL_ARTIFACT_PATH}'."
        ) from error


def read_run_metadata() -> dict[str, Any]:
    """Lee el estado, los parámetros y las métricas del run en MLflow."""

    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
    run = client.get_run(RUN_ID)

    return {
        "experiment_id": run.info.experiment_id,
        "run_status": run.info.status,
        "params": dict(run.data.params),
        "metrics": dict(run.data.metrics),
    }


def build_input_ranges() -> dict[str, dict[str, float]]:
    """Toma los rangos mínimo y máximo directamente del contrato IrisInput."""

    propiedades = IrisInput.model_json_schema()["properties"]

    return {
        nombre: {
            "minimum": propiedades[nombre]["minimum"],
            "maximum": propiedades[nombre]["maximum"],
        }
        for nombre in FEATURE_NAMES
    }


def build_model_metadata() -> dict[str, Any]:
    """Arma la información que expone el endpoint GET /model-info."""

    try:
        run_data = read_run_metadata()

    except Exception as error:
        logger.warning(
            "run_metadata_unavailable",
            extra={"event_data": {"run_id": RUN_ID, "error": str(error)}},
        )

        run_data = {
            "experiment_id": None,
            "run_status": None,
            "params": {},
            "metrics": {},
        }

    return {
        "model_name": "RandomForestClassifier",
        "model_uri": f"runs:/{RUN_ID}/{MODEL_ARTIFACT_PATH}",
        "run_id": RUN_ID,
        "tracking_uri": MLFLOW_TRACKING_URI,
        "experiment_id": run_data["experiment_id"],
        "run_status": run_data["run_status"],
        "artifact_path": MODEL_ARTIFACT_PATH,
        "feature_names": FEATURE_NAMES,
        "target_classes": {
            str(clave): nombre
            for clave, nombre in SPECIES_NAMES.items()
        },
        "input_ranges": build_input_ranges(),
        "params": run_data["params"],
        "metrics": run_data["metrics"],
        "loaded_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Ejecuta acciones durante el inicio y cierre de la API.

    El modelo se carga una sola vez al iniciar la aplicación,
    no en cada petición.
    """

    global model, model_metadata

    model = load_mlflow_model()
    model_metadata = build_model_metadata()

    logger.info(
        "model_loaded",
        extra={
            "event_data": {
                "run_id": RUN_ID,
                "model_uri": model_metadata["model_uri"],
                "tracking_uri": MLFLOW_TRACKING_URI,
            }
        },
    )

    yield

    model = None
    logger.info("api_shutdown")


app = FastAPI(
    title="API de Clasificación de Flores Iris",
    description=(
        "Servicio de inferencia que carga un modelo "
        "Random Forest registrado en MLflow."
    ),
    version="2.1.0",
    lifespan=lifespan,
)


# =========================================================
# MIDDLEWARE: ID de petición, tiempo y log por petición
# =========================================================

@app.middleware("http")
async def log_and_time_requests(
    request: Request,
    call_next,
) -> Response:
    """
    Asigna un identificador a cada petición, mide su tiempo total
    y escribe una línea JSON al terminar.
    """

    incoming_id = request.headers.get("X-Request-ID", "")
    request_id = incoming_id[:64] if incoming_id else uuid.uuid4().hex

    request.state.request_id = request_id
    start_time = time.perf_counter()

    try:
        response = await call_next(request)

    except Exception:
        failed_ms = round((time.perf_counter() - start_time) * 1000, 3)

        logger.exception(
            "request_failed",
            extra={
                "event_data": {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": 500,
                    "process_time_ms": failed_ms,
                }
            },
        )
        raise

    process_time_ms = (time.perf_counter() - start_time) * 1000

    response.headers["X-Process-Time-Ms"] = f"{process_time_ms:.3f}"
    response.headers["X-Request-ID"] = request_id

    logger.info(
        "request_completed",
        extra={
            "event_data": {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "process_time_ms": round(process_time_ms, 3),
            }
        },
    )

    return response


# =========================================================
# ENDPOINTS
# =========================================================

@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "API de clasificación Iris",
        "documentation": "/docs",
        "health": "/health",
        "model_info": "/model-info",
        "prediction": "/predict",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health() -> HealthResponse:
    """
    Informa si la aplicación y el modelo están disponibles.
    """

    model_is_loaded = model is not None

    return HealthResponse(
        status="online",
        model_status=(
            "loaded"
            if model_is_loaded
            else "not_loaded"
        ),
        model_name="RandomForestClassifier",
        run_id=RUN_ID,
        tracking_uri=MLFLOW_TRACKING_URI,
    )


@app.get(
    "/model-info",
    response_model=ModelInfoResponse,
)
def get_model_info() -> ModelInfoResponse:
    """
    Describe el modelo cargado: run de origen, parámetros,
    métricas y rangos válidos de entrada.
    """

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo no está disponible.",
        )

    return ModelInfoResponse(**model_metadata)


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    data: IrisInput,
    request: Request,
) -> PredictionResponse:
    """
    Valida la entrada, ejecuta la inferencia y registra el resultado.
    """

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo no está disponible.",
        )

    request_id = getattr(request.state, "request_id", None)
    prediction_start = time.perf_counter()

    try:
        input_data = pd.DataFrame(
            [data.model_dump()],
            columns=FEATURE_NAMES,
        )

        predicted_class = int(
            model.predict(input_data)[0]
        )

        confidence: float | None = None

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(
                input_data
            )[0]

            confidence = round(
                float(max(probabilities)),
                4,
            )

        process_time_ms = round(
            (time.perf_counter() - prediction_start) * 1000,
            3,
        )

        species = SPECIES_NAMES[predicted_class]

        low_confidence = (
            confidence is not None
            and confidence < LOW_CONFIDENCE_THRESHOLD
        )

        logger.info(
            "prediction_completed",
            extra={
                "event_data": {
                    "request_id": request_id,
                    "features": data.model_dump(),
                    "prediction": species,
                    "class_id": predicted_class,
                    "confidence": confidence,
                    "low_confidence": low_confidence,
                    "model_run_id": RUN_ID,
                    "process_time_ms": process_time_ms,
                }
            },
        )

        if low_confidence:
            logger.warning(
                "low_confidence_prediction",
                extra={
                    "event_data": {
                        "request_id": request_id,
                        "prediction": species,
                        "confidence": confidence,
                        "threshold": LOW_CONFIDENCE_THRESHOLD,
                    }
                },
            )

        return PredictionResponse(
            prediction=species,
            class_id=predicted_class,
            confidence=confidence,
            model_run_id=RUN_ID,
            process_time_ms=process_time_ms,
        )

    except Exception as error:
        logger.exception(
            "prediction_failed",
            extra={"event_data": {"request_id": request_id}},
        )

        raise HTTPException(
            status_code=500,
            detail="No fue posible realizar la predicción.",
        ) from error
