# Laboratorio 3. Deep Learning, reconocimiento de lenguaje de señas (ASL)

CC3084 Data Science, Universidad del Valle de Guatemala, Semestre II 2026.

Fernando Rueda - 23748
Fernando Hernández - 23645

Clasificador de letras del alfabeto ASL a partir de imágenes de manos, el primer
prototipo del motor de reconocimiento para la startup SignBridge. El objetivo es
reconocer, letra por letra, las señas que hace una persona frente a una cámara.

El dataset es ASL Alphabet de Kaggle, unas 87,000 imágenes a color de 200x200 en
29 clases, las 26 letras más las clases `space`, `del` y `nothing`. Se descarga
con kagglehub a un cache fuera del repositorio, así que las imágenes no se
versionan en git, solo el código que las descarga y las usa.

## Estructura

```
notebooks/                cuadernos de analisis exploratorio, preprocesamiento y modelado
src/asl_data.py           descarga del dataset y utilidades de acceso a las clases
src/preprocesamiento.py   pipeline de preprocesamiento (submuestreo, 64x64, normalizacion)
docs/                     documentacion del preprocesamiento y del plan de modelos
data/procesado/           dataset procesado que genera el pipeline (no se versiona)
reports/figuras/          figuras que exportan los cuadernos (no se versionan)
requirements.txt          dependencias del proyecto
```

## Cómo correrlo

TensorFlow requiere Python 3.10 a 3.12, no funciona con 3.13 ni 3.14, así que
conviene crear el entorno con una de esas versiones.

```
python3.12 -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows
pip install -r requirements.txt
```

La primera vez que se corre un cuaderno, `src/asl_data.py` descarga el dataset
con kagglehub (cerca de 1 GB) a `~/.cache/kagglehub/`. Es un dataset público, no
hacen falta credenciales de Kaggle. Luego se abre el cuaderno del análisis
exploratorio:

```
jupyter notebook notebooks/eda-asl.ipynb
```
