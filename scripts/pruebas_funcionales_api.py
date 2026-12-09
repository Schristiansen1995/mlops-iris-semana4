"""
Pruebas funcionales de la API de clasificación Iris.

Uso (con la API encendida):
    python scripts/pruebas_funcionales_api.py
    python scripts/pruebas_funcionales_api.py --url http://localhost:8000 --repeticiones 20

Qué revisa:
    1. /health informa que el modelo está cargado y /model-info responde.
    2. Seis predicciones válidas distintas coinciden con la especie esperada.
    3. Seis entradas inválidas son rechazadas con código 422.
    4. Cada caso válido se repite para medir tiempos de respuesta.

Evidencia generada en la carpeta evidencias/:
    resultados_predicciones.csv
    resumen_tiempos.csv
"""

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

import httpx


BASE_DIR = Path(__file__).resolve().parent.parent
EVIDENCIAS_DIR = BASE_DIR / "evidencias"

# Ejemplos reales del dataset Iris; la especie esperada es la etiqueta original.
CASOS_VALIDOS = [
    {
        "nombre": "setosa_1",
        "especie_esperada": "setosa",
        "datos": {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    },
    {
        "nombre": "setosa_2",
        "especie_esperada": "setosa",
        "datos": {"sepal_length": 4.9, "sepal_width": 3.0, "petal_length": 1.4, "petal_width": 0.2},
    },
    {
        "nombre": "versicolor_1",
        "especie_esperada": "versicolor",
        "datos": {"sepal_length": 7.0, "sepal_width": 3.2, "petal_length": 4.7, "petal_width": 1.4},
    },
    {
        "nombre": "versicolor_2",
        "especie_esperada": "versicolor",
        "datos": {"sepal_length": 6.4, "sepal_width": 3.2, "petal_length": 4.5, "petal_width": 1.5},
    },
    {
        "nombre": "virginica_1",
        "especie_esperada": "virginica",
        "datos": {"sepal_length": 6.3, "sepal_width": 3.3, "petal_length": 6.0, "petal_width": 2.5},
    },
    {
        "nombre": "virginica_2",
        "especie_esperada": "virginica",
        "datos": {"sepal_length": 5.8, "sepal_width": 2.7, "petal_length": 5.1, "petal_width": 1.9},
    },
]

# Caso frontera: fila 138 del dataset Iris. El modelo se equivoca con confianza baja (0.53),
# así que sirve para revisar la bandera de baja confianza en los logs. Es informativo: no cuenta como fallo.
CASO_FRONTERA = {
    "nombre": "frontera_virginica_confusa",
    "especie_esperada": "virginica",
    "datos": {"sepal_length": 6.0, "sepal_width": 3.0, "petal_length": 4.8, "petal_width": 1.8},
}

# Entradas que la API debe rechazar con 422.
CASOS_INVALIDOS = [
    {
        "nombre": "valor_nulo",
        "datos": {"sepal_length": None, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    },
    {
        "nombre": "texto_en_lugar_de_numero",
        "datos": {"sepal_length": "cinco", "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    },
    {
        "nombre": "numero_entre_comillas",
        "datos": {"sepal_length": "5.1", "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    },
    {
        "nombre": "campo_faltante",
        "datos": {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4},
    },
    {
        "nombre": "fuera_de_rango",
        "datos": {"sepal_length": 20.0, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    },
    {
        "nombre": "campo_extra",
        "datos": {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2, "color": "rojo"},
    },
]


def medir_prediccion(cliente: httpx.Client, datos: dict) -> dict:
    """Envía una petición a /predict y mide el tiempo que tarda en el cliente."""

    inicio = time.perf_counter()
    respuesta = cliente.post("/predict", json=datos)
    latencia_cliente_ms = (time.perf_counter() - inicio) * 1000

    cuerpo = {}
    if respuesta.headers.get("content-type", "").startswith("application/json"):
        cuerpo = respuesta.json()

    return {
        "codigo_http": respuesta.status_code,
        "cuerpo": cuerpo,
        "latencia_cliente_ms": latencia_cliente_ms,
        "tiempo_servidor_ms": float(respuesta.headers.get("X-Process-Time-Ms", "nan")),
        "request_id": respuesta.headers.get("X-Request-ID", ""),
    }


def percentil(valores: list[float], porcentaje: float) -> float:
    """Percentil por rango más cercano: suficiente para una muestra pequeña."""

    ordenados = sorted(valores)
    posicion = max(0, math.ceil(porcentaje / 100 * len(ordenados)) - 1)
    return ordenados[posicion]


def resumen_tiempos(valores: list[float]) -> dict:
    return {
        "muestras": len(valores),
        "promedio_ms": round(statistics.mean(valores), 3),
        "mediana_ms": round(statistics.median(valores), 3),
        "p95_ms": round(percentil(valores, 95), 3),
        "minimo_ms": round(min(valores), 3),
        "maximo_ms": round(max(valores), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Pruebas funcionales de la API Iris.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Dirección de la API.")
    parser.add_argument(
        "--repeticiones",
        type=int,
        default=20,
        help="Repeticiones por caso válido para medir tiempos (por defecto, 20).",
    )
    args = parser.parse_args()

    EVIDENCIAS_DIR.mkdir(parents=True, exist_ok=True)

    fallos: list[str] = []
    filas_predicciones: list[dict] = []
    tiempos_por_caso: dict[str, list[dict]] = {}

    try:
        with httpx.Client(base_url=args.url, timeout=10.0) as cliente:
            # ---------------------------------------------
            # 1. Estado y metadatos
            # ---------------------------------------------
            print("\n1. Estado de la API")

            salud = cliente.get("/health").json()
            print(f"   /health      status={salud['status']}  model_status={salud['model_status']}")

            if salud["model_status"] != "loaded":
                fallos.append("/health no informa que el modelo esté cargado")

            info_respuesta = cliente.get("/model-info")
            if info_respuesta.status_code != 200:
                fallos.append(f"/model-info respondió {info_respuesta.status_code}")
            else:
                info = info_respuesta.json()
                print(
                    f"   /model-info  run_id={info['run_id']}  "
                    f"accuracy={info['metrics'].get('accuracy')}"
                )
                if info["run_id"] != salud["run_id"]:
                    fallos.append("El run_id de /model-info no coincide con /health")

            # ---------------------------------------------
            # 2. Predicciones válidas
            # ---------------------------------------------
            print("\n2. Predicciones válidas (6 casos distintos)")

            for caso in CASOS_VALIDOS:
                resultado = medir_prediccion(cliente, caso["datos"])
                cuerpo = resultado["cuerpo"]
                especie = cuerpo.get("prediction", "")
                correcto = (
                    resultado["codigo_http"] == 200
                    and especie == caso["especie_esperada"]
                )

                if not correcto:
                    fallos.append(
                        f"{caso['nombre']}: se esperaba {caso['especie_esperada']} "
                        f"y se recibió {especie or resultado['codigo_http']}"
                    )

                print(
                    f"   {caso['nombre']:<16} esperada={caso['especie_esperada']:<11} "
                    f"recibida={especie:<11} confianza={cuerpo.get('confidence')}  "
                    f"{'OK' if correcto else 'FALLO'}"
                )

                filas_predicciones.append({
                    "tipo": "valido",
                    "caso": caso["nombre"],
                    "entrada": json.dumps(caso["datos"]),
                    "codigo_http": resultado["codigo_http"],
                    "especie_esperada": caso["especie_esperada"],
                    "especie_predicha": especie,
                    "confianza": cuerpo.get("confidence"),
                    "resultado": "OK" if correcto else "FALLO",
                    "latencia_cliente_ms": round(resultado["latencia_cliente_ms"], 3),
                    "tiempo_servidor_ms": round(resultado["tiempo_servidor_ms"], 3),
                    "tiempo_prediccion_ms": cuerpo.get("process_time_ms"),
                    "request_id": resultado["request_id"],
                })

            # Caso frontera: solo informativo, no cuenta como fallo.
            resultado = medir_prediccion(cliente, CASO_FRONTERA["datos"])
            cuerpo = resultado["cuerpo"]
            print(
                f"   {CASO_FRONTERA['nombre']} (informativo) recibida={cuerpo.get('prediction')} "
                f"confianza={cuerpo.get('confidence')}"
            )
            filas_predicciones.append({
                "tipo": "frontera",
                "caso": CASO_FRONTERA["nombre"],
                "entrada": json.dumps(CASO_FRONTERA["datos"]),
                "codigo_http": resultado["codigo_http"],
                "especie_esperada": CASO_FRONTERA["especie_esperada"],
                "especie_predicha": cuerpo.get("prediction", ""),
                "confianza": cuerpo.get("confidence"),
                "resultado": "INFORMATIVO",
                "latencia_cliente_ms": round(resultado["latencia_cliente_ms"], 3),
                "tiempo_servidor_ms": round(resultado["tiempo_servidor_ms"], 3),
                "tiempo_prediccion_ms": cuerpo.get("process_time_ms"),
                "request_id": resultado["request_id"],
            })

            # ---------------------------------------------
            # 3. Entradas inválidas
            # ---------------------------------------------
            print("\n3. Entradas inválidas (se espera 422)")

            for caso in CASOS_INVALIDOS:
                resultado = medir_prediccion(cliente, caso["datos"])
                correcto = resultado["codigo_http"] == 422

                if not correcto:
                    fallos.append(
                        f"{caso['nombre']}: se esperaba 422 y se recibió {resultado['codigo_http']}"
                    )

                print(
                    f"   {caso['nombre']:<26} codigo={resultado['codigo_http']}  "
                    f"{'OK' if correcto else 'FALLO'}"
                )

                filas_predicciones.append({
                    "tipo": "invalido",
                    "caso": caso["nombre"],
                    "entrada": json.dumps(caso["datos"]),
                    "codigo_http": resultado["codigo_http"],
                    "especie_esperada": "",
                    "especie_predicha": "",
                    "confianza": "",
                    "resultado": "OK" if correcto else "FALLO",
                    "latencia_cliente_ms": round(resultado["latencia_cliente_ms"], 3),
                    "tiempo_servidor_ms": round(resultado["tiempo_servidor_ms"], 3),
                    "tiempo_prediccion_ms": "",
                    "request_id": resultado["request_id"],
                })

            # ---------------------------------------------
            # 4. Tiempos de respuesta
            # ---------------------------------------------
            print(f"\n4. Tiempos de respuesta ({args.repeticiones} repeticiones por caso válido)")

            for caso in CASOS_VALIDOS:
                muestras = []

                for _ in range(args.repeticiones):
                    resultado = medir_prediccion(cliente, caso["datos"])

                    if resultado["codigo_http"] != 200:
                        fallos.append(f"{caso['nombre']}: respuesta {resultado['codigo_http']} al medir tiempos")
                        continue

                    muestras.append(resultado)

                tiempos_por_caso[caso["nombre"]] = muestras

    except httpx.ConnectError:
        print(f"\nNo se pudo conectar con {args.url}. Revise que la API esté encendida.")
        return 1

    # ---------------------------------------------
    # Guardar evidencia
    # ---------------------------------------------
    columnas_predicciones = [
        "tipo", "caso", "entrada", "codigo_http", "especie_esperada",
        "especie_predicha", "confianza", "resultado", "latencia_cliente_ms",
        "tiempo_servidor_ms", "tiempo_prediccion_ms", "request_id",
    ]

    ruta_predicciones = EVIDENCIAS_DIR / "resultados_predicciones.csv"
    with ruta_predicciones.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas_predicciones)
        escritor.writeheader()
        escritor.writerows(filas_predicciones)

    filas_resumen = []
    todas_las_latencias: list[float] = []
    todos_los_servidor: list[float] = []

    for nombre, muestras in tiempos_por_caso.items():
        latencias = [m["latencia_cliente_ms"] for m in muestras]
        servidor = [m["tiempo_servidor_ms"] for m in muestras]
        todas_las_latencias.extend(latencias)
        todos_los_servidor.extend(servidor)

        if latencias:
            filas_resumen.append({
                "caso": nombre,
                "medida": "cliente",
                **resumen_tiempos(latencias),
            })
            filas_resumen.append({
                "caso": nombre,
                "medida": "servidor_middleware",
                **resumen_tiempos(servidor),
            })

    if todas_las_latencias:
        filas_resumen.append({"caso": "TODOS", "medida": "cliente", **resumen_tiempos(todas_las_latencias)})
        filas_resumen.append({"caso": "TODOS", "medida": "servidor_middleware", **resumen_tiempos(todos_los_servidor)})

    ruta_resumen = EVIDENCIAS_DIR / "resumen_tiempos.csv"
    columnas_resumen = [
        "caso", "medida", "muestras", "promedio_ms", "mediana_ms",
        "p95_ms", "minimo_ms", "maximo_ms",
    ]
    with ruta_resumen.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas_resumen)
        escritor.writeheader()
        escritor.writerows(filas_resumen)

    print("\nResumen de tiempos (ms, medido en el cliente)")
    print(f"   {'caso':<18}{'n':>5}{'promedio':>11}{'mediana':>10}{'p95':>10}{'máximo':>10}")
    for fila in filas_resumen:
        if fila["medida"] != "cliente":
            continue
        print(
            f"   {fila['caso']:<18}{fila['muestras']:>5}{fila['promedio_ms']:>11}"
            f"{fila['mediana_ms']:>10}{fila['p95_ms']:>10}{fila['maximo_ms']:>10}"
        )

    print(f"\nEvidencia: {ruta_predicciones}")
    print(f"Evidencia: {ruta_resumen}")

    if fallos:
        print("\nPRUEBAS CON FALLOS:")
        for fallo in fallos:
            print(f"   - {fallo}")
        return 1

    print("\nTODAS LAS PRUEBAS FUNCIONALES PASARON")
    return 0


if __name__ == "__main__":
    sys.exit(main())
