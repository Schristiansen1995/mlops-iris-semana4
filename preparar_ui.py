# preparar_ui.py
# Se ejecuta UNA sola vez, con el entorno activo:  python preparar_ui.py
#
# En algunos computadores con Windows, MLflow UI se abre en blanco porque el registro de Windows
# marca los archivos .js como texto plano y el navegador se niega a ejecutarlos.
# Este script crea un pequeño archivo dentro del entorno virtual (venv) que le indica a Python
# que los archivos .js son JavaScript. No modifica nada fuera de la carpeta del taller.

import os
import sys
import sysconfig

if sys.prefix == sys.base_prefix:
    print("Primero active el entorno virtual (debe aparecer (venv) al inicio de la línea) y vuelva a ejecutar.")
    sys.exit(1)

carpeta = sysconfig.get_paths()["purelib"]          # venv\Lib\site-packages
archivo = os.path.join(carpeta, "fix_js_mime.pth")
with open(archivo, "w", encoding="utf-8") as f:
    f.write("import mimetypes; mimetypes.add_type('text/javascript', '.js')\n")

print("Listo. MLflow UI ya puede abrirse con:")
print("  mlflow ui --backend-store-uri sqlite:///mlflow.db")
