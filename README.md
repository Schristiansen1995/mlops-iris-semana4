# MLOps Open Source - Santoto
## Estandarización de Pipelines y Control de Calidad de Datos

**Especialización en Ciencia de Datos**  
**Seminario de Grado II**  
**Universidad Santo Tomás**

---

# Descripción

Este proyecto implementa un pipeline reproducible para el entrenamiento de un modelo de Machine Learning utilizando el conjunto de datos **Iris**.

El objetivo es aplicar conceptos de **MLOps**, automatizando el flujo de preparación de datos, validación de calidad, entrenamiento del modelo, registro de experimentos mediante MLflow y pruebas automatizadas.

El pipeline fue desarrollado siguiendo las buenas prácticas de reproducibilidad propuestas en el laboratorio **MLOps Open Source - Santoto**.

---

# Objetivos

- Automatizar el pipeline de entrenamiento mediante un único comando.
- Validar la calidad de los datos antes del entrenamiento.
- Garantizar la reproducibilidad del experimento.
- Registrar métricas y parámetros con MLflow.
- Documentar completamente el proceso para que pueda ser reproducido por un tercero.

---

# Tecnologías utilizadas

- Python 3.13
- MLflow
- Scikit-Learn
- Pandas
- Pytest
- Joblib
- Visual Studio Code

---

# Estructura del proyecto

```text
MLOPS-IRIS-SANTOTO
│
├── data
│   └── processed
│       ├── train.csv
│       └── test.csv
│
├── mlruns
│
├── models
│   └── model.pkl
│
├── src
│   ├── prepare.py
│   ├── train.py
│   └── validate_data.py
│
├── tests
│   └── test_model.py
│
├── scripts
│   └── pruebas_funcionales_api.py
│
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── Dockerfile.mlflow
├── docker-compose.yml
├── data_contract.json
├── README.md
├── requirements.txt
├── app.py
├── preparar_ui.py
├── romper_datos.py
├── run_pipeline.py
└── mlflow.db
```

---

# Creación del entorno

## 1. Crear el entorno virtual

- Abrir una terminal en Visual Studio Code.
```powershell
python -m venv .venv
```

- Activar el entorno.
```powershell
.venv\Scripts\Activate.ps1
```

- La terminal debe mostrar algo similar a:
```text
(.venv) PS C:\MLOPS-IRIS-SANTOTO>
```

---

## 2. Instalar las dependencias

```powershell
pip install -r requirements.txt
```

---

# Ejecución del proyecto

## Paso 1. Preparación de datos

- Ejecutar:
```powershell
python src/prepare.py
```

- Resultado esperado:
```text
Cargando dataset Iris...
Preparación de datos finalizada.
Registros entrenamiento : 120
Registros prueba        : 30
```

- Se generan:
```text
data/processed/train.csv
data/processed/test.csv
```

---

## Paso 2. Validación de datos

- Ejecutar:
```powershell
python src/validate_data.py
```

El sistema verifica:

- Tipos de datos.
- Valores nulos.
- Rangos permitidos.
- Clases válidas.

- Salida esperada:
```text
Contrato aplicado: data_contract.json
Validación exitosa: train.csv (120 registros revisados).
Validación exitosa: test.csv (30 registros revisados).
Todos los archivos cumplen el contrato de calidad.
```

---

## Paso 3. Entrenamiento

- Ejecutar:
```powershell
python src/train.py
```

- Salida esperada:
```text
Entrenamiento finalizado.
Accuracy : 0.9000
F1 Score : 0.8997
Modelo almacenado en:
models/model.pkl
Run ID:
3959cabac784ef897adb59156ed353d
```
---

# Visualización de MLflow

- Abrir una segunda terminal.

Activar nuevamente el entorno.

```powershell
.venv\Scripts\Activate.ps1
```

Ejecutar MLflow.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

La terminal mostrará:

```text
INFO: Uvicorn running on

http://127.0.0.1:5000
```

Si en Windows la página aparece en blanco, ejecutar una sola vez `python preparar_ui.py` (con el entorno activo) y volver a iniciar MLflow.

Abrir el navegador.

```text
http://localhost:5000
```

Debe visualizarse el experimento:

```text
Proyecto_Final_Grado
```

Dentro del experimento se registran:

- Accuracy
- F1 Score
- Parámetros
- Modelo entrenado
- Run ID

---

# Ejecución del pipeline completo

El proyecto incluye un script de automatización.

Ejecutar:

```powershell
python run_pipeline.py
```

Este comando ejecuta automáticamente:

1. Preparación de datos.
2. Validación.
3. Entrenamiento.
4. Registro en MLflow.
5. Pruebas automatizadas.

---

# Ejecución de pruebas

```powershell
python -m pytest tests/ -v
```

Resultado esperado:

```text
======================

10 passed

======================
```

---

# Validaciones implementadas

El archivo

```text
validate_data.py
```

realiza las siguientes verificaciones.

| Validación    | Descripción                                           |
|---------------|-------------------------------------------------------|
| Tipos         | Verifica que los datos sean numéricos.                |
| Valores nulos | Comprueba ausencia de datos faltantes.                |
| Rangos        | Verifica valores mínimos y máximos permitidos.        |
| Dominio       | La variable species solo admite 0, 1 y 2.             |
| Columnas      | Comprueba que existan todas las columnas esperadas.   |

---

# Contrato de Datos

El archivo

```text
data_contract.json
```

define el contrato oficial para futuras inferencias.

Incluye:

- Tipos de datos.
- Variables requeridas.
- Rangos permitidos.
- Ejemplo válido.
- Ejemplo inválido.

---

# Resultados obtenidos

Modelo utilizado:

```text
RandomForestClassifier
```

Resultados registrados en MLflow.

| Métrica       | Valor  |
|---------------|--------|
| Accuracy      | 0.9000 |
| F1 Score      | 0.8997 |

---

# Evidencias de ejecución

Durante el desarrollo del laboratorio se verificó correctamente:

1.) Preparación del conjunto de datos.
2.) Validación de calidad.
3.) Entrenamiento del modelo.
4.) Registro del experimento en MLflow.
5.) Almacenamiento del modelo.
6.) Ejecución satisfactoria de las pruebas automatizadas.

---

# Práctica: Rompe el pipeline

El script `romper_datos.py` altera a propósito `train.csv` para simular siete problemas de calidad de datos.

```powershell
python romper_datos.py              # lista los escenarios
python romper_datos.py 3            # aplica el escenario 3
python run_pipeline.py --sin-preparar
python romper_datos.py restaurar    # deja los datos limpios
```

La opción `--sin-preparar` es necesaria: si se ejecuta la preparación, los datos alterados se regeneran limpios.

---

# Segunda parte: Despliegue del modelo mediante FastAPI

> **Nota:** desde la tercera parte, `app.py` carga el modelo desde MLflow usando el RUN_ID. Para ejecutar la API actual, siga las instrucciones de la sección «Tercera parte: serving con MLflow».

- Una vez finalizado el pipeline de preparación, validación y entrenamiento, el modelo almacenado en:
```text
models/model.pkl
```

- puede ser utilizado para realizar predicciones fuera del entorno de entrenamiento.

Para ello, el proyecto incorpora una API desarrollada con **FastAPI**, encargada de cargar el modelo entrenado, validar los datos enviados por el usuario y devolver la clasificación correspondiente.

- Esta extensión permite pasar de un pipeline de entrenamiento a un servicio básico de inferencia:

```text
Datos
  ↓
Preparación y validación
  ↓
Entrenamiento
  ↓
Modelo model.pkl
  ↓
API FastAPI
  ↓
Solicitud de predicción
  ↓
Clasificación de la flor
```

---

# Objetivos de la segunda parte

- Publicar el modelo entrenado mediante una API.
- Permitir el consumo del modelo desde otras aplicaciones.
- Validar cada solicitud antes de ejecutar una predicción.
- Proporcionar documentación interactiva mediante Swagger UI.
- Incorporar un endpoint para verificar el estado del servicio.
- Diferenciar la validación del entrenamiento de la validación en inferencia.
- Aproximar el proyecto a un escenario de despliegue en producción.

---

# Tecnologías incorporadas

Además de las tecnologías utilizadas en el pipeline, esta segunda parte incorpora:

- FastAPI
- Uvicorn
- Pydantic
- Swagger UI

FastAPI permite construir el servicio web, mientras que Uvicorn se utiliza como servidor para ejecutar la aplicación.

Pydantic se encarga de validar los tipos de datos, los campos obligatorios y los rangos permitidos antes de enviar la información al modelo.

---

# Arquitectura de inferencia

La arquitectura implementada funciona de la siguiente manera:

```text
Usuario o aplicación cliente
            ↓
      Solicitud HTTP
            ↓
        FastAPI
            ↓
 Validación con Pydantic
            ↓
 RandomForestClassifier
            ↓
       Predicción
            ↓
      Respuesta JSON
```

- El modelo no se entrena nuevamente cada vez que se realiza una solicitud. La API carga el archivo `model.pkl` y lo utiliza exclusivamente para realizar inferencias.

---

# Creación de la API

- En la raíz del proyecto se crea el archivo:

```text
app.py
```

- La ubicación del archivo es:

```text
MLOPS-IRIS-SANTOTO/
├── app.py
├── run_pipeline.py
├── data_contract.json
└── ...
```

- El archivo app.py contiene:
+ la configuración de FastAPI, 
+ la estructura de entrada de datos, 
+ la carga del modelo y 
+ los endpoints disponibles.


---

# Endpoints disponibles

La API implementa cuatro endpoints: tres principales y `/model-info`, que describe el modelo cargado.

| Método        | Endpoint    | Descripción                                                     |
|---------------|-------------|-----------------------------------------------------------------|
| GET           | `/`         | Muestra un mensaje general y la ruta de la documentación.       |
| GET           | `/health`   | Permite verificar que la API y el modelo estén disponibles.     |
| GET           | `/model-info` | Describe el run de origen, parámetros, métricas y rangos de entrada. |
| POST          | `/predict`  | Recibe las medidas de una flor y devuelve su clasificación.     |

---

# Endpoint principal [http://127.0.0.1:8000/docs]

- Al acceder a (default GET / Root):

```text
http://127.0.0.1:8000/
```

la API devuelve:

```json
{
  "message": "API de clasificación Iris",
  "documentation": "/docs"
}
```

---

# Endpoint de estado [health]

- El endpoint:
```text
GET /health
```
- permite comprobar que el servicio se encuentra activo.
Respuesta esperada:
```json
{
  "status": "online",
  "model": "RandomForestClassifier"
}
```

Este tipo de endpoint puede ser utilizado por herramientas de monitoreo o plataformas de despliegue para verificar la disponibilidad de la aplicación.

---

# Endpoint de predicción

El endpoint:

```text
POST /predict
```

recibe cuatro medidas de una flor:

| Variable       |           Descripción                     |
|----------------|-------------------------------------------|
| `sepal_length` | Longitud del sépalo en centímetros.       |
| `sepal_width`  | Ancho del sépalo en centímetros.          |
| `petal_length` | Longitud del pétalo en centímetros.       |
| `petal_width`  | Ancho del pétalo en centímetros.          |

A partir de estas variables, el modelo clasifica la flor en una de las siguientes especies:

| Class ID       | Especie    |
|----------------|------------|
|       0        |  Setosa    |
|       1        | Versicolor |
|       2        | Virginica  |

---

# Actualización de dependencias

- El archivo:
```text
requirements.txt
```

- debe contener las dependencias necesarias tanto para el pipeline como para la API.

```text
mlflow==3.17.2
scikit-learn==1.9.1
pandas==3.0.5
joblib==1.6.0
pytest==9.2.0
fastapi==0.165.0
uvicorn==0.54.0
httpx==0.29.0
```

`httpx` solo se necesita para probar la API con pruebas automatizadas (`TestClient`).

- Después de actualizar el archivo, ejecutar:

```powershell
pip install -r requirements.txt
```

---

# Preparación del modelo

Antes de iniciar la API debe existir el modelo entrenado:

```text
models/model.pkl
```

Para generarlo o actualizarlo, activar el entorno virtual:

```powershell
.venv\Scripts\Activate.ps1
```

Ejecutar el pipeline completo:

```powershell
python run_pipeline.py
```

El pipeline realiza:

1. Preparación de los datos.
2. Validación de calidad.
3. Entrenamiento del modelo.
4. Registro del experimento en MLflow.
5. Ejecución de pruebas automatizadas.
6. Almacenamiento del modelo entrenado.

El archivo generado será:

```text
models/model.pkl
```

La API no podrá iniciar correctamente si este archivo no existe.

---

# Ejecución de la API

Abrir una nueva terminal en Visual Studio Code y activar el entorno virtual. Si PowerShell bloquea la activación, ejecutar antes el primer comando:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.venv\Scripts\Activate.ps1
```

Iniciar el servidor:

```powershell
uvicorn app:app --reload --port 8000
```

La terminal debe mostrar un mensaje similar a:

```text
Uvicorn running on http://127.0.0.1:8000
```

La opción:

```text
--reload
```

permite reiniciar automáticamente el servidor cuando se detectan cambios en el código. Esta opción es apropiada para desarrollo local.

---

# Documentación interactiva

- FastAPI genera automáticamente una interfaz de documentación basada en OpenAPI.
- Para acceder a Swagger UI, abrir:

```text
http://localhost:8000/docs
```

Desde esta interfaz es posible:

- Consultar los endpoints disponibles.
- Revisar la estructura esperada de los datos.
- Ejecutar solicitudes de prueba.
- Visualizar los códigos de respuesta.
- Comprobar los resultados del modelo.

---

# Prueba de una predicción válida

En la documentación interactiva, seleccionar:

```text
POST /predict
```

Presionar:

```text
Try it out
```

Utilizar la siguiente entrada:

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

Presionar:

```text
Execute
```

Respuesta esperada:

```json
{
  "prediction": "setosa",
  "class_id": 0
}
```


1. Iris Setosa
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
- Resultado esperado
{
  "prediction": "setosa"
}



2. Iris Versicolor
{
  "sepal_length": 6.0,
  "sepal_width": 2.9,
  "petal_length": 4.5,
  "petal_width": 1.5
}
- Resultado esperado
{
  "prediction": "versicolor"
}


3. Iris Virginica
{
  "sepal_length": 6.7,
  "sepal_width": 3.1,
  "petal_length": 5.6,
  "petal_width": 2.4
}
- Resultado esperado
{
  "prediction": "virginica"
}


## Otros casos de prueba
- Setosa
{
  "sepal_length": 4.9,
  "sepal_width": 3.0,
  "petal_length": 1.4,
  "petal_width": 0.2
}
- Versicolor
{
  "sepal_length": 5.8,
  "sepal_width": 2.7,
  "petal_length": 4.1,
  "petal_width": 1.0
}
- Virginica
{
  "sepal_length": 7.2,
  "sepal_width": 3.2,
  "petal_length": 6.0,
  "petal_width": 1.8
}


# Casos para probar la validación (Pydantic)
- Valor nulo
{
  "sepal_length": null,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
- Tipo incorrecto
{
  "sepal_length": "cinco",
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
- Campo faltante
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_width": 0.2
}
- Valor fuera de rango
{
  "sepal_length": -3.2,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}


# Con estos ejemplos podemos demostrar en Swagger UI tres escenarios:

+ Predicción correcta de las tres especies (Setosa, Versicolor y Virginica).
+ Validación automática de datos mediante Pydantic.
+ Manejo de errores HTTP cuando la información enviada no cumple el esquema esperado.


>La respuesta se entrega en formato JSON, lo que permite que la API pueda ser consumida por aplicaciones web, móviles, sistemas empresariales u otros servicios.

---

# Recordemos...Prueba de una entrada inválida

También se puede probar la API con datos que incumplan el contrato de entrada:

```json
{
  "sepal_length": "cinco",
  "sepal_width": null,
  "petal_length": 20,
  "petal_width": -1
}
```

Esta solicitud contiene diferentes errores:

- `sepal_length` no es un valor numérico.
- `sepal_width` contiene un valor nulo.
- `petal_length` supera el rango permitido.
- `petal_width` se encuentra por debajo del rango permitido.

FastAPI y Pydantic rechazan la solicitud antes de llamar al modelo.

>La API devuelve un error de validación con código HTTP:

```text
422 Unprocessable Entity
```

>La respuesta identifica los campos que no cumplen las reglas definidas.

---

# Validaciones de entrada

La clase:

```text
IrisInput
```

>define el contrato de entrada para cada solicitud realizada a la API.

## Las reglas implementadas son:

| Variable          | Tipo              |            Mínimo | Máximo         |
|-------------------|------------------:|------------------:|---------------:|
| `sepal_length`    | float             |           4.0     |       8.0      |
| `sepal_width`     | float             |           2.0     |       4.5      |
| `petal_length`    | float             |           1.0     |       7.0      |
| `petal_width`     | float             |           0.1     |       2.5      |

>La configuración:

```python
model_config = ConfigDict(extra="forbid")
```
>impide que el usuario envíe campos adicionales que no hayan sido definidos en el modelo de entrada.

---

# Niveles de validación del proyecto

El proyecto implementa dos niveles diferentes de validación.

## Validación antes del entrenamiento

- El archivo:
```text
src/validate_data.py
```
- verifica los conjuntos de entrenamiento y prueba antes de entrenar el modelo.
```text
train.csv
test.csv
```

>Esta validación comprueba:
- Columnas requeridas.
- Tipos de datos.
- Valores nulos.
- Rangos permitidos.
- Dominio de la variable objetivo.
- Integridad de los conjuntos de datos.

Su propósito es proteger el pipeline de entrenamiento.

## Validación durante la inferencia

- La clase:
```text
IrisInput
```
- valida cada solicitud enviada al endpoint:
```text
POST /predict
```

>Esta validación comprueba:

- Presencia de los campos obligatorios.
- Tipos de datos.
- Rangos permitidos.
- Ausencia de atributos adicionales.

Su propósito es proteger el servicio de inferencia.

La diferencia puede resumirse así:

```text
validate_data.py
└── Protege el entrenamiento del modelo.

IrisInput en app.py
└── Protege las predicciones realizadas por la API.
```

---

# Relación con el contrato de datos

El archivo:

```text
data_contract.json
```

>establece las características oficiales de los datos utilizados por el proyecto.

El contrato de datos y el modelo `IrisInput` deben mantener reglas consistentes respecto a:

- Nombre de las variables.
- Tipos de datos.
- Campos obligatorios.
- Rangos permitidos.
- Valores válidos.

Esta consistencia evita diferencias entre los datos utilizados durante el entrenamiento y los datos recibidos durante la inferencia.

---

# Flujo completo del proyecto

Con la incorporación de FastAPI, el proyecto implementa un flujo de extremo a extremo:

```text
Dataset Iris
      ↓
Preparación de datos
      ↓
Validación de calidad
      ↓
Entrenamiento
      ↓
Evaluación
      ↓
Registro en MLflow
      ↓
Almacenamiento de model.pkl
      ↓
Carga del modelo en FastAPI
      ↓
Validación de solicitudes
      ↓
Predicción
      ↓
Respuesta JSON
```

---

# Ejecución conjunta de MLflow y FastAPI

MLflow y FastAPI pueden ejecutarse simultáneamente en terminales diferentes.

## Terminal 1: pipeline

```powershell
.venv\Scripts\Activate.ps1
python run_pipeline.py
```

## Terminal 2: interfaz de MLflow

```powershell
.venv\Scripts\Activate.ps1
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

MLflow estará disponible en:

```text
http://localhost:5000
```

## Terminal 3: API de inferencia

```powershell
.venv\Scripts\Activate.ps1
uvicorn app:app --reload --port 8000
```

>La documentación de la API estará disponible en:

```text
http://localhost:8000/docs
```

Cada servicio utiliza un puerto diferente:

| Servicio      |    Puerto  |
|---------------|-----------:|
| MLflow        |    5000    |
| FastAPI       |    8000    |

---

# Estructura actualizada del proyecto

```text
MLOPS-IRIS-SANTOTO
│
├── data
│   └── processed
│       ├── train.csv
│       └── test.csv
│
├── mlruns
│
├── models
│   └── model.pkl
│
├── src
│   ├── prepare.py
│   ├── train.py
│   └── validate_data.py
│
├── tests
│   └── test_model.py
│
├── app.py
├── data_contract.json
├── mlflow.db
├── README.md
├── requirements.txt
└── run_pipeline.py
```

---

# Resultados de la segunda parte

Con la incorporación de FastAPI se logra:

1. Cargar automáticamente el modelo entrenado.
2. Publicar el modelo mediante una API REST.
3. Validar cada solicitud antes de realizar una inferencia.
4. Clasificar flores Iris mediante datos enviados en formato JSON.
5. Proporcionar documentación interactiva con Swagger UI.
6. Implementar un endpoint para verificar el estado del servicio.
7. Separar el proceso de entrenamiento del proceso de inferencia.
8. Preparar el proyecto para su integración con otras aplicaciones.

---

# Conclusión

>La primera parte
del proyecto permitió construir un pipeline reproducible para preparar datos, validar su calidad, entrenar un modelo, registrar experimentos con MLflow y ejecutar pruebas automatizadas.

>La segunda parte 
permitió publicar el modelo mediante FastAPI, transformando el archivo `model.pkl` en un servicio de inferencia que puede ser consumido por usuarios u otras aplicaciones.

>De esta manera, 
el proyecto representa un flujo básico de MLOps:

```text
                        Pipeline
                            ↓
                        Generación del modelo
                            ↓
                        Publicación mediante FastAPI
                            ↓
                        Validación de solicitudes
                            ↓
                        Predicción
                            ↓
                        Consumo por una aplicación
```

Esta implementación se ejecuta localmente y establece las bases para posteriores etapas de despliegue, monitoreo, versionamiento y actualización continua del modelo.

---

---

# Tercera parte: serving con MLflow

# Actualización del proyecto: Serving con MLflow y FastAPI

En esta fase del proyecto se incorporó una capa de **Serving** mediante **FastAPI**, 
permitiendo que el modelo entrenado deje de utilizarse únicamente durante el entrenamiento y pueda ser consumido por 
aplicaciones externas mediante una API REST.

Para lograr este objetivo fue necesario actualizar el pipeline y agregar nuevos componentes al proyecto.

---

# Archivos actualizados

## `src/train.py`

Se modificó el proceso de entrenamiento para:

- Registrar automáticamente el modelo en **MLflow**.
- Obtener el **RUN_ID** generado durante el entrenamiento.
- Construir la **Model URI** utilizada posteriormente por FastAPI.
- Mostrar en consola la información necesaria para desplegar el modelo.

Salida esperada:

```text
Entrenamiento finalizado.

Accuracy: 0.9000
F1-score: 0.8997

Modelo local:
models/model.pkl

MLflow Run ID:
2ce13361e2e949fca6d35fe1b9ade61f

Model URI para FastAPI:
runs:/2ce13361e2e949fca6d35fe1b9ade61f/iris_model
```

---

## `app.py`

Se implementó una API REST utilizando **FastAPI** que realiza las siguientes funciones:

- Carga el modelo registrado en MLflow mediante su **RUN_ID**.
- Valida automáticamente las solicitudes utilizando **Pydantic**.
- Expone los endpoints:

| Método | Endpoint   | Descripción                          |
|--------|------------|--------------------------------------|
| GET    | `/`        | Información general del servicio     |
| GET    | `/health`  | Estado de la API y del modelo        |
| POST   | `/predict` | Realiza la inferencia del modelo     |

---

# Ejecución del proyecto

El proyecto se ejecuta utilizando **tres terminales**.

---

# Terminal 1 - Pipeline de entrenamiento

Activar el entorno virtual (si PowerShell lo bloquea, ejecutar antes `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`).

```powershell
.venv\Scripts\Activate.ps1
```

Ejecutar el pipeline.

```powershell
python run_pipeline.py
```

Este comando ejecuta automáticamente:

1. Preparación de datos.
2. Validación de calidad.
3. Entrenamiento del modelo.
4. Registro del experimento en MLflow.
5. Generación del RUN_ID.
6. Almacenamiento del modelo.
7. Ejecución de pruebas automatizadas.

Al finalizar se mostrará una salida similar a:

```text
MLflow Run ID:
2ce13361e2e949fca6d35fe1b9ade61f

Model URI para FastAPI:
runs:/2ce13361e2e949fca6d35fe1b9ade61f/iris_model
```

---

# Terminal 2 - MLflow

Abrir una nueva terminal.

Activar el entorno virtual (si PowerShell lo bloquea, ejecutar antes `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`).

```powershell
.venv\Scripts\Activate.ps1
```

Iniciar la interfaz de MLflow.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Abrir el navegador en:

```text
http://localhost:5000
```

Desde esta interfaz es posible consultar:

- Experimentos.
- Parámetros.
- Métricas.
- Artefactos.
- Modelos registrados.
- RUN_ID.
- Model URI.

---

# Terminal 3 - FastAPI

Abrir una tercera terminal.

Activar el entorno virtual (si PowerShell lo bloquea, ejecutar antes `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`).

```powershell
.venv\Scripts\Activate.ps1
```

Configurar las variables de entorno. El RUN_ID se copia de la salida de la Terminal 1 (línea `MLflow Run ID`) o de MLflow UI; el de este ejemplo no sirve en otro computador.

```powershell
$env:MLFLOW_RUN_ID="PEGAR_AQUI_SU_RUN_ID"
$env:MLFLOW_TRACKING_URI="sqlite:///mlflow.db"
```

Estas variables solo existen en la terminal donde se escriben. Si se cierra la terminal, hay que definirlas de nuevo.

Iniciar el servidor FastAPI.

```powershell
uvicorn app:app --reload --port 8000
```

La consola mostrará un resultado similar a:

```text
Cargando modelo desde MLflow...

Tracking URI:
sqlite:///mlflow.db

Run ID:
2ce13361e2e949fca6d35fe1b9ade61f

Model URI:
runs:/2ce13361e2e949fca6d35fe1b9ade61f/iris_model

Modelo cargado correctamente.

Uvicorn running on http://127.0.0.1:8000
```

---

# Direcciones del proyecto

| Servicio                            |                       URL     |
|-------------------------------------|-------------------------------|
| MLflow                              | http://localhost:5000         |
| Swagger UI                          | http://localhost:8000/docs    |
| Endpoint `/health`                  | http://localhost:8000/health  |
| Endpoint `/model-info`              | http://localhost:8000/model-info |
| Endpoint `/predict`                 | http://localhost:8000/predict |

---

# Flujo completo de ejecución

```text
Terminal 1
──────────────
python run_pipeline.py
        │
        ▼
Entrenamiento
        │
        ▼
MLflow registra el modelo
        │
        ▼
Genera RUN_ID y Model URI


Terminal 2
──────────────
mlflow ui
        │
        ▼
Visualización de experimentos


Terminal 3
──────────────
uvicorn app:app
        │
        ▼
Carga el modelo desde MLflow
        │
        ▼
API REST disponible
        │
        ▼
POST /predict
        │
        ▼
Predicción de la especie
```

## Resultado

Con esta actualización el proyecto evoluciona desde un **pipeline reproducible de entrenamiento** hacia una solución  de **MLOps**, 
donde el modelo se registra en MLflow, se recupera mediante su **RUN_ID** y se publica como un servicio REST utilizando FastAPI, 
permitiendo que aplicaciones externas consuman el modelo mediante solicitudes HTTP en formato JSON.

---

# Medición del tiempo de respuesta

La respuesta de `/predict` incluye `process_time_ms` (tiempo de la inferencia) y el encabezado `X-Process-Time-Ms` (tiempo total dentro de FastAPI). Para medir el tiempo que percibe el cliente, guardar el JSON de una flor en `flor.json` y ejecutar en PowerShell:

```powershell
curl.exe -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@flor.json" -w "`ntime_total: %{time_total}`n"
```

`time_total` se expresa en segundos.

---

# Cuarta parte: Docker, Compose y pruebas funcionales

En esta parte la API se empaqueta en contenedores, escribe logs en JSON, expone los metadatos del modelo en `/model-info` y se prueba con un script que deja evidencia en la carpeta `evidencias/`.

## Archivos nuevos

| Archivo | Descripción |
|---------|-------------|
| `Dockerfile` | Imagen de la API (FastAPI y cliente de MLflow). |
| `Dockerfile.mlflow` | Imagen del servidor de MLflow (tracking server e interfaz web). |
| `docker-compose.yml` | Levanta los dos servicios, con healthcheck y volumen persistente. |
| `.env.example` | Plantilla del archivo `.env`, donde va el `MLFLOW_RUN_ID`. |
| `.dockerignore` | Excluye del build lo que no hace falta en la imagen. |
| `.gitignore` | Evita subir al repositorio el entorno, la base de MLflow y los `.env`. |
| `scripts/pruebas_funcionales_api.py` | Pruebas funcionales y de tiempos de respuesta. |

## Variables de entorno

| Variable | Valor de ejemplo | Para qué sirve |
|----------|------------------|----------------|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | Servidor de MLflow. Entrenando desde tu PC se usa `localhost`; dentro de Compose, la API usa `http://mlflow:5000`. Si no se define, se usa la base local `mlflow.db`. |
| `MLFLOW_RUN_ID` | el ID que imprime `train.py` | Run del modelo que sirve la API. Es obligatoria. |
| `MLFLOW_MODEL_ARTIFACT` | `iris_model` | Nombre del artefacto del modelo. |
| `LOW_CONFIDENCE_THRESHOLD` | `0.60` | Umbral para marcar predicciones de baja confianza en los logs. |
| `LOG_LEVEL` | `INFO` | Nivel de los logs. |

## Problema con el encabezado Host

Al llamar al servidor de MLflow desde otro contenedor, MLflow 3 responde `Invalid Host header - possible DNS rebinding attack detected`. MLflow valida el encabezado `Host` para evitar ataques de DNS rebinding, así que hay que listar los nombres permitidos con `--allowed-hosts`. Ya está configurado en `Dockerfile.mlflow`:

```text
--allowed-hosts "mlflow:5000,mlflow,localhost:5000,localhost,127.0.0.1:5000,127.0.0.1"
```

Con esa lista, `localhost`, `127.0.0.1` y `mlflow` responden normalmente. Un host desconocido recibe `200` en `/health`, pero `403` al buscar experimentos en `/api/2.0/mlflow/experiments/search`.

## Endpoint `/model-info`

Responde con el run de origen, la URI del modelo, los parámetros, las métricas y los rangos válidos de entrada. Ejemplo resumido:

```json
{
  "model_name": "RandomForestClassifier",
  "model_uri": "runs:/<RUN_ID>/iris_model",
  "run_status": "FINISHED",
  "target_classes": {"0": "setosa", "1": "versicolor", "2": "virginica"},
  "metrics": {"accuracy": 0.9, "f1_score": 0.8997},
  "params": {"n_estimators": "100", "random_state": "42", "test_size": "0.2"}
}
```

## Logs en formato JSON

Cada petición y cada predicción escribe una línea JSON en la consola de la API. Ejemplo de una predicción (los valores cambian en cada ejecución):

```json
{"timestamp": "2026-12-06T20:02:06.463+00:00", "level": "INFO", "event": "prediction_completed", "request_id": "2ecd4f4281e6431a85cdec9a033806fa", "features": {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}, "prediction": "setosa", "class_id": 0, "confidence": 1.0, "low_confidence": false, "model_run_id": "<RUN_ID>", "process_time_ms": 20.124}
```

| Evento | Cuándo aparece |
|--------|----------------|
| `model_loaded` | Al iniciar la API, cuando el modelo ya está cargado desde MLflow. |
| `request_completed` | Al terminar cualquier petición (método, ruta, código y tiempo). |
| `prediction_completed` | En cada predicción válida (entradas, especie, confianza y tiempo). |
| `low_confidence_prediction` | Cuando la confianza es menor al umbral `LOW_CONFIDENCE_THRESHOLD`. |
| `request_failed` / `prediction_failed` | Errores inesperados, con su traza. |

Cada respuesta incluye el encabezado `X-Request-ID`, que sirve para seguir una petición en los logs. Las líneas de arranque de uvicorn no son JSON; es normal.

## Docker y Docker Compose

Requisito: Docker Desktop abierto y en estado "running". Desde la carpeta del proyecto, en PowerShell:

1. Levantar el servidor de MLflow:

```powershell
docker compose up -d mlflow
```

2. Entrenar contra ese servidor, para que el modelo quede registrado dentro del contenedor:

```powershell
.venv\Scripts\Activate.ps1
$env:MLFLOW_TRACKING_URI="http://localhost:5000"
python src\train.py
```

Copia el valor de `MLflow Run ID`.

3. Crear el archivo `.env` y pegar el Run ID:

```powershell
copy .env.example .env
notepad .env
```

Debe quedar así: `MLFLOW_RUN_ID=<tu_run_id>`.

4. Construir y levantar la API:

```powershell
docker compose up -d --build api
docker compose ps
docker compose logs api --tail 20
```

5. Probar la API:

```powershell
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/model-info
```

Para apagar todo sin borrar los experimentos, usa `docker compose down`. Con `docker compose down -v` también se borra el volumen `mlflow_data`, y con él todos los experimentos.

## Pruebas funcionales

Con la API encendida, desde la carpeta del proyecto:

```powershell
python scripts\pruebas_funcionales_api.py --url http://localhost:8000 --repeticiones 20
```

El script hace cuatro revisiones:

1. `/health` y `/model-info` responden, y el `run_id` coincide.
2. Seis predicciones válidas de distintas flores (dos por especie) devuelven la especie esperada.
3. Seis entradas inválidas (valor nulo, texto, número entre comillas, campo faltante, fuera de rango y campo extra) devuelven `422`.
4. Cada caso válido se repite 20 veces para medir tiempos de respuesta.

Al terminar deja la evidencia en `evidencias\resultados_predicciones.csv` y `evidencias\resumen_tiempos.csv`. Si alguna prueba falla, el script lo imprime y termina con código de error.

## Checklist de evidencias

- [ ] Swagger UI (`/docs`) con una predicción exitosa.
- [ ] Respuesta de `/model-info`.
- [ ] Interfaz de MLflow (`http://localhost:5000`) con el experimento y el run.
- [ ] `docker compose ps` con los dos servicios activos.
- [ ] `docker compose logs api` con líneas JSON.
- [ ] Consola con "TODAS LAS PRUEBAS FUNCIONALES PASARON".
- [ ] Archivos `resultados_predicciones.csv` y `resumen_tiempos.csv`.

## Solución de problemas

| Síntoma | Causa probable | Solución |
|---------|----------------|----------|
| La API no arranca y el log dice que falta `MLFLOW_RUN_ID` | No existe `.env` o el Run ID está vacío | Completa `.env` y ejecuta `docker compose up -d --build api` |
| "No fue posible cargar el modelo desde MLflow" | El Run ID no existe en el servidor (por ejemplo, se entrenó con la base local `mlflow.db`) | Entrena con `MLFLOW_TRACKING_URI=http://localhost:5000` y usa el nuevo Run ID |
| `Invalid Host header` | Se llamó al servidor con un nombre que no está en `--allowed-hosts` | Usa `localhost`, `127.0.0.1` o `mlflow`, o agrega el nombre en `Dockerfile.mlflow` |
| `docker compose` no conecta | Docker Desktop está cerrado | Abre Docker Desktop y espera a que diga que está en ejecución |
| `503` en `/predict` | El modelo no se cargó al iniciar | Revisa `docker compose logs api` |

---

# Autor

**Santiago Christiansen García**
Especialización en Ciencia de Datos
Universidad Santo Tomás
Seminario de Grado II