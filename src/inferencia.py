"""Inferencia sobre fotografias tomadas fuera del dataset.

El dataset de Kaggle ya viene recortado en cuadros de 200x200 con la mano
centrada. Una foto tomada con un telefono no se parece en nada a eso: es
rectangular, de varios megapixeles y la mano ocupa una fraccion del cuadro.
Este modulo hace la traduccion, de modo que una foto cualquiera termine en el
mismo formato que el modelo vio durante el entrenamiento:

  1. Recorte a cuadrado (centrado, o la caja que se le indique).
  2. Reduccion a 64x64 con el mismo filtro Lanczos del preprocesamiento.
  3. Normalizacion a [0, 1].

Si alguno de estos pasos difiere del preprocesamiento original, el modelo
recibe imagenes de una distribucion distinta a la que aprendio y las
predicciones no valen nada, asi que los pasos 2 y 3 reutilizan directamente las
funciones de preprocesamiento.py en vez de reimplementarlas.
"""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import preprocesamiento

LADO = preprocesamiento.LADO

# Nombre de archivo -> etiqueta. Acepta "A.jpg", "A_1.jpg", "A_test.jpg",
# "space_2.jpg", de modo que las fotos se pueden nombrar con la letra y un
# numero de toma.
PATRON = re.compile(r"^(space|nothing|del|[A-Z])(?:[_-].*)?$", re.IGNORECASE)


def etiqueta_de(ruta):
    """Deduce la clase esperada a partir del nombre del archivo, o None."""
    m = PATRON.match(Path(ruta).stem)
    if not m:
        return None
    etiqueta = m.group(1)
    return etiqueta if etiqueta.islower() else etiqueta.upper()


def recorte_cuadrado(im, caja=None):
    """Recorta la imagen a un cuadrado.

    Sin caja, toma el cuadrado centrado del lado mas corto, que es lo razonable
    cuando la mano esta al centro del encuadre. Con caja (izq, arriba, der,
    abajo) usa esa region, util cuando la mano quedo descentrada.
    """
    if caja is not None:
        return im.crop(caja)
    ancho, alto = im.size
    lado = min(ancho, alto)
    izq = (ancho - lado) // 2
    arriba = (alto - lado) // 2
    return im.crop((izq, arriba, izq + lado, arriba + lado))


def preparar(ruta, caja=None, lado=LADO):
    """Convierte una foto en el tensor 64x64x3 normalizado que espera el modelo.

    Devuelve (imagen 64x64x3 float32 en [0, 1], recorte cuadrado en tamano
    original) para poder mostrar lado a lado lo que se le dio al modelo.
    """
    with Image.open(ruta) as im:
        cuadrado = recorte_cuadrado(im.convert("RGB"), caja)
        reducida = np.asarray(cuadrado.resize((lado, lado), Image.LANCZOS))
    return preprocesamiento.normalizar(reducida), cuadrado


def cargar_carpeta(carpeta, caja=None, lado=LADO):
    """Prepara todas las fotos de una carpeta.

    Devuelve (X, etiquetas, rutas). Las etiquetas salen del nombre del archivo
    y pueden traer None si algun nombre no sigue el patron.
    """
    rutas = sorted(
        p for p in Path(carpeta).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".heic", ".webp"}
    )
    if not rutas:
        return np.empty((0, lado, lado, 3), dtype=np.float32), [], []
    imagenes = [preparar(p, caja, lado)[0] for p in rutas]
    return np.stack(imagenes), [etiqueta_de(p) for p in rutas], rutas


def predecir(modelo, X, clases, top=3):
    """Predice y devuelve (etiquetas predichas, confianza, top-k por imagen).

    El top-k importa mas que la prediccion sola: si la letra correcta aparece
    de segunda con probabilidad parecida, el modelo esta dudando entre dos
    opciones, que es muy distinto de estar equivocado con seguridad.
    """
    probas = np.asarray(modelo.predict(X, verbose=0))
    orden = np.argsort(-probas, axis=1)[:, :top]
    predichas = [clases[i] for i in orden[:, 0]]
    confianza = probas[np.arange(len(probas)), orden[:, 0]]
    topk = [[(clases[j], float(probas[i, j])) for j in fila] for i, fila in enumerate(orden)]
    return predichas, confianza, topk


def graficar(rutas, esperadas, predichas, confianza, caja=None, columnas=5, titulo=None):
    """Muestra cada foto con su prediccion, en verde si acerto y rojo si no."""
    n = len(rutas)
    filas = int(np.ceil(n / columnas))
    # Alto generoso por fila: el titulo de cada foto ocupa dos lineas y con menos
    # espacio los titulos de una fila se encaraman sobre las imagenes de la anterior.
    fig, ejes = plt.subplots(filas, columnas, figsize=(2.3 * columnas, 3.0 * filas))
    for eje, ruta, esperada, predicha, conf in zip(
        np.atleast_1d(ejes).ravel(), rutas, esperadas, predichas, confianza
    ):
        eje.imshow(preparar(ruta, caja)[1])
        acierto = esperada == predicha
        eje.set_title(
            f"{esperada} -> {predicha}\n{conf:.0%}",
            fontsize=9,
            color="#1a7f37" if acierto else "#c0392b",
        )
    for eje in np.atleast_1d(ejes).ravel():
        eje.axis("off")
    if titulo:
        fig.suptitle(titulo)
    # h_pad separa las filas; el rect deja libre la franja de arriba para el suptitle.
    fig.tight_layout(h_pad=2.5, rect=(0, 0, 1, 0.97) if titulo else None)
    return fig
