"""
romper_datos.py
Práctica "Rompe el pipeline" · Seminario de Grado II · Sesión 4

Altera a propósito el archivo data/processed/train.csv para simular
problemas reales de calidad de datos. Después se ejecuta el pipeline
SIN la etapa de preparación, para ver qué etapa detecta el problema.

Uso (con el entorno activo, en la carpeta del proyecto):
    python romper_datos.py            -> lista los escenarios
    python romper_datos.py 3          -> aplica el escenario 3
    python run_pipeline.py --sin-preparar
    python romper_datos.py restaurar  -> deja los datos limpios otra vez

Cada escenario parte siempre de datos limpios: los errores no se acumulan.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from prepare import TEST_FILE, TRAIN_FILE, prepare_data  # noqa: E402

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

ESCENARIOS = {
    1: "Alguien escribió la palabra 'cinco' en lugar de un número.",
    2: "Un sensor falló y dejó una celda vacía en petal_width.",
    3: "Un registro se digitó en milímetros en lugar de centímetros.",
    4: "Apareció una especie con código 3, que no existe.",
    5: "La extracción olvidó traer todas las flores virginica.",
    6: "El 40 % de las etiquetas quedó mal asignado.",
    7: "Las 30 flores de prueba también se copiaron en entrenamiento.",
}


def cargar_limpio() -> pd.DataFrame:
    """Regenera los CSV limpios y devuelve el conjunto de entrenamiento."""
    prepare_data()
    return pd.read_csv(TRAIN_FILE)


def aplicar(numero: int) -> None:
    datos = cargar_limpio()

    if numero == 1:
        datos["sepal_length"] = datos["sepal_length"].astype(object)
        datos.loc[0, "sepal_length"] = "cinco"
    elif numero == 2:
        datos.loc[5, "petal_width"] = np.nan
    elif numero == 3:
        datos.loc[7, FEATURES] = datos.loc[7, FEATURES] * 10
    elif numero == 4:
        datos.loc[3, "species"] = 3
    elif numero == 5:
        datos = datos[datos["species"] != 2]
    elif numero == 6:
        rng = np.random.default_rng(7)
        filas = rng.choice(len(datos), size=int(0.4 * len(datos)), replace=False)
        datos.loc[filas, "species"] = (datos.loc[filas, "species"] + 1) % 3
    elif numero == 7:
        prueba = pd.read_csv(TEST_FILE)
        datos = pd.concat([datos, prueba], ignore_index=True)

    datos.to_csv(TRAIN_FILE, index=False)

    print("\n" + "=" * 70)
    print(f"ESCENARIO {numero} APLICADO")
    print(ESCENARIOS[numero])
    print("=" * 70)
    print("Voten en el chat: ¿qué etapa lo detiene?")
    print("  A) Validación   B) Entrenamiento   C) Pruebas   D) Nadie")
    print("Luego ejecuten:  python run_pipeline.py --sin-preparar")


def main() -> None:
    if len(sys.argv) < 2:
        print("Escenarios disponibles:")
        for numero, descripcion in ESCENARIOS.items():
            print(f"  {numero}. {descripcion}")
        print("\nUso: python romper_datos.py <número>  |  python romper_datos.py restaurar")
        return

    opcion = sys.argv[1].strip().lower()

    if opcion == "restaurar":
        prepare_data()
        print("\nDatos restaurados. Ejecute: python run_pipeline.py")
        return

    if not opcion.isdigit() or int(opcion) not in ESCENARIOS:
        print(f"Opción no válida: {opcion}. Use un número del 1 al {len(ESCENARIOS)} o 'restaurar'.")
        sys.exit(1)

    aplicar(int(opcion))


if __name__ == "__main__":
    main()
