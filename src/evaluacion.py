"""Metricas de evaluacion compartidas por los cuatro modelos.

Los dos CNN, el MLP y el Random Forest se comparan con exactamente las mismas
metricas sobre la misma particion, asi que conviene calcularlas en un solo
lugar en vez de repetirlas en cada cuaderno:

  - exactitud global y macro precision / recall / F1
  - metricas por clase, para ver que letras se le dificultan al modelo
  - matriz de confusion, completa y restringida a los grupos de letras
    visualmente similares (M/N/S/T y R/U/V/W) del analisis exploratorio

Las macro promedian todas las clases con el mismo peso. Como el dataset quedo
balanceado por construccion (600 imagenes por clase), macro y ponderado dan casi
lo mismo, pero la macro es la honesta si alguna clase quedara corta.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import split


def predecir(modelo, X):
    """Devuelve el indice de clase predicho, sea el modelo de Keras o de sklearn.

    Keras devuelve probabilidades por clase (n, 29) y hay que quedarse con el
    argmax; sklearn ya devuelve la etiqueta. Asi los cuadernos llaman siempre
    igual sin importar que modelo estan evaluando.
    """
    try:
        y_pred = modelo.predict(X, verbose=0)  # Keras acepta verbose
    except TypeError:
        y_pred = modelo.predict(X)  # sklearn no
    y_pred = np.asarray(y_pred)
    return y_pred.argmax(axis=1) if y_pred.ndim > 1 else y_pred


def metricas(y_real, y_pred):
    """Diccionario con exactitud y las macro de precision, recall y F1."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_real, y_pred, average="macro", zero_division=0
    )
    return {
        "exactitud": float(np.mean(y_real == y_pred)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def metricas_por_clase(y_real, y_pred, clases):
    """DataFrame con precision, recall, F1 y soporte de cada clase."""
    precision, recall, f1, soporte = precision_recall_fscore_support(
        y_real, y_pred, labels=range(len(clases)), zero_division=0
    )
    return pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "soporte": soporte},
        index=clases,
    )


def evaluar(modelo, X, y_real, clases, nombre="modelo", mostrar=True):
    """Evalua un modelo y devuelve (metricas, predicciones).

    Es el punto de entrada que usan los cuadernos: calcula las metricas
    globales, imprime un resumen con las clases mas dificiles y deja las
    predicciones para graficar la matriz de confusion.
    """
    y_pred = predecir(modelo, X)
    m = metricas(y_real, y_pred)
    if mostrar:
        print(f"{nombre}")
        print(f"  exactitud : {m['exactitud']:.4f}")
        print(f"  precision : {m['precision']:.4f}  (macro)")
        print(f"  recall    : {m['recall']:.4f}  (macro)")
        print(f"  F1        : {m['f1']:.4f}  (macro)")
        peores = metricas_por_clase(y_real, y_pred, clases).nsmallest(5, "f1")
        print("  clases con menor F1:", ", ".join(f"{c} ({f:.2f})" for c, f in peores["f1"].items()))
    return m, y_pred


def graficar_confusion(y_real, y_pred, clases, titulo="Matriz de confusion", normalizar=True, ax=None):
    """Dibuja la matriz de confusion; normalizada muestra la fraccion por fila."""
    cm = confusion_matrix(y_real, y_pred, labels=range(len(clases)))
    if normalizar:
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalizar else None)
    ax.set_xticks(range(len(clases)), clases, rotation=90, fontsize=7)
    ax.set_yticks(range(len(clases)), clases, fontsize=7)
    ax.set_xlabel("prediccion")
    ax.set_ylabel("real")
    ax.set_title(titulo)
    ax.figure.colorbar(im, ax=ax, fraction=0.046)
    return ax


def confusion_de_grupo(y_real, y_pred, clases, grupo):
    """Matriz de confusion restringida a un grupo de letras similares.

    Toma solo las imagenes cuya clase real esta en el grupo y cuenta a que
    clase fueron a parar, para ver si el modelo las confunde entre si o si el
    error se va hacia fuera del grupo.
    """
    idx = [clases.index(c) for c in grupo if c in clases]
    mascara = np.isin(y_real, idx)
    cm = confusion_matrix(y_real[mascara], y_pred[mascara], labels=idx)
    return pd.DataFrame(cm, index=[clases[i] for i in idx], columns=[clases[i] for i in idx])


def exactitud_por_grupo(y_real, y_pred, clases, grupos=None):
    """DataFrame con la exactitud dentro de cada grupo de letras similares.

    Ademas de acertar, reporta que fraccion de los errores se queda dentro del
    grupo: si la mayoria se queda adentro, el modelo si aisla el grupo pero no
    distingue sus letras, que es justo el riesgo que anticipo el EDA.
    """
    grupos = grupos or split.GRUPOS_SIMILARES
    filas = {}
    for nombre, letras in grupos.items():
        idx = [clases.index(c) for c in letras if c in clases]
        mascara = np.isin(y_real, idx)
        if not mascara.any():
            continue
        aciertos = y_real[mascara] == y_pred[mascara]
        errores = ~aciertos
        dentro = np.isin(y_pred[mascara][errores], idx)
        filas[nombre] = {
            "letras": " ".join(letras),
            "imagenes": int(mascara.sum()),
            "exactitud": float(aciertos.mean()),
            "errores dentro del grupo": float(dentro.mean()) if errores.any() else 0.0,
        }
    return pd.DataFrame(filas).T


def comparar(resultados):
    """Tabla comparativa a partir de {nombre del modelo: metricas}.

    Ordena de mejor a peor exactitud, que es la tabla que resume el ejercicio
    de comparacion final entre los cuatro modelos.
    """
    tabla = pd.DataFrame(resultados).T[["exactitud", "precision", "recall", "f1"]]
    return tabla.sort_values("exactitud", ascending=False)
