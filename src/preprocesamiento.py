"""Preprocesamiento del dataset ASL Alphabet.

Convierte la carpeta de entrenamiento cruda (87,000 imagenes de 200x200) en un
dataset procesado y compacto listo para entrenar:

  1. Submuestreo: 600 imagenes por clase, elegidas al azar con semilla fija.
  2. Reduccion: de 200x200 a 64x64 pixeles con filtro Lanczos (antialiasing).
  3. Normalizacion: los pixeles pasan de enteros [0, 255] a flotantes [0, 1].

El resultado se guarda en data/procesado/asl_64x64_600.npz. En disco los
pixeles se guardan como uint8 (ocupan 4 veces menos que en flotante) y la
normalizacion a [0, 1] la aplica cargar_procesado() al leer el archivo, de modo
que los modelos siempre reciben flotantes en [0, 1].

Uso directo:  python src/preprocesamiento.py
"""

from pathlib import Path

import numpy as np
from PIL import Image

import asl_data

SEMILLA = 23645
IMAGENES_POR_CLASE = 600
LADO = 64

RUTA_SALIDA = Path(__file__).resolve().parent.parent / "data" / "procesado" / "asl_64x64_600.npz"


def submuestrear(train, clase, n=IMAGENES_POR_CLASE, semilla=SEMILLA):
    """Elige n imagenes al azar de una clase, reproducible por la semilla.

    La semilla se combina con el nombre de la clase para que cada clase tenga
    su propia seleccion pero el conjunto completo sea siempre el mismo.
    """
    rutas = asl_data.imagenes_de(train, clase)
    rng = np.random.default_rng([semilla, *clase.encode()])
    idx = rng.choice(len(rutas), size=min(n, len(rutas)), replace=False)
    return [rutas[i] for i in sorted(idx)]


def cargar_reducida(ruta, lado=LADO):
    """Abre una imagen, la pasa a RGB y la reduce a lado x lado con Lanczos.

    Lanczos filtra las frecuencias altas antes de submuestrear, asi la
    reduccion 200 -> 64 no introduce aliasing en los bordes de la mano.
    """
    with Image.open(ruta) as im:
        return np.asarray(im.convert("RGB").resize((lado, lado), Image.LANCZOS))


def normalizar(x):
    """Convierte pixeles uint8 [0, 255] a float32 [0, 1]."""
    return np.asarray(x, dtype=np.float32) / 255.0


def procesar(train=None):
    """Corre el pipeline completo y devuelve (X uint8, y, clases).

    X queda con forma (n, 64, 64, 3), y con el indice de clase de cada imagen
    y clases con los nombres en el orden que codifica y.
    """
    if train is None:
        train = asl_data.ruta_train()
    clases = asl_data.listar_clases(train)
    imagenes, etiquetas = [], []
    for i, clase in enumerate(clases):
        for ruta in submuestrear(train, clase):
            imagenes.append(cargar_reducida(ruta))
            etiquetas.append(i)
        print(f"{clase}: {etiquetas.count(i)} imagenes")
    X = np.stack(imagenes)
    y = np.asarray(etiquetas, dtype=np.int64)
    return X, y, clases


def guardar(X, y, clases, ruta=RUTA_SALIDA):
    """Guarda el dataset procesado comprimido en un .npz."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, X=X, y=y, clases=np.asarray(clases))
    return ruta


def cargar_procesado(ruta=RUTA_SALIDA):
    """Lee el .npz y devuelve (X float32 en [0, 1], y, clases)."""
    with np.load(ruta, allow_pickle=False) as datos:
        return normalizar(datos["X"]), datos["y"], [str(c) for c in datos["clases"]]


if __name__ == "__main__":
    X, y, clases = procesar()
    ruta = guardar(X, y, clases)
    mb = ruta.stat().st_size / 1e6
    print(f"\nGuardado {ruta} ({mb:.0f} MB): X {X.shape}, {len(clases)} clases")
