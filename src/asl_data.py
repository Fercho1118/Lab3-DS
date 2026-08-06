"""Descarga y acceso al dataset ASL Alphabet de Kaggle.

El dataset se baja con kagglehub a un cache fuera del repositorio, asi que las
87,000 imagenes nunca se versionan en git. Este modulo resuelve la ruta de la
carpeta de entrenamiento y ofrece utilidades para recorrer las clases.
"""

from pathlib import Path

import kagglehub

DATASET = "grassknoted/asl-alphabet"


def ruta_train():
    """Descarga el dataset (si no esta en cache) y devuelve la carpeta de entrenamiento.

    La estructura de Kaggle anida la carpeta, queda en
    asl_alphabet_train/asl_alphabet_train/<clase>/<imagen>.jpg
    """
    base = Path(kagglehub.dataset_download(DATASET))
    train = base / "asl_alphabet_train" / "asl_alphabet_train"
    if not train.is_dir():
        # Por si una version futura no anida la carpeta
        candidatos = list(base.rglob("asl_alphabet_train"))
        train = next((c for c in candidatos if (c / "A").is_dir()), base)
    return train


def listar_clases(train):
    """Nombres de las clases (carpetas), ordenados."""
    return sorted(p.name for p in train.iterdir() if p.is_dir())


def imagenes_de(train, clase):
    """Rutas de todas las imagenes de una clase."""
    return sorted((train / clase).glob("*.jpg"))


def conteo_por_clase(train):
    """Diccionario clase -> numero de imagenes."""
    return {c: len(imagenes_de(train, c)) for c in listar_clases(train)}
