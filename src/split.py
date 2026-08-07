"""Particion entrenamiento/validacion/prueba del dataset procesado.

Los cuatro modelos del laboratorio (dos CNN, un MLP y un Random Forest) tienen
que ver exactamente las mismas imagenes en cada particion, si no la comparacion
final no es justa. Este modulo centraliza esa particion en un solo lugar:

  - 70% entrenamiento, 15% validacion, 15% prueba, como quedo definido en el
    analisis exploratorio.
  - Estratificada por clase: cada particion conserva las 29 clases balanceadas.
  - Semilla fija, asi que la particion es siempre la misma sin importar quien
    corra el cuaderno ni en que orden.

Uso tipico desde un cuaderno de modelado:

    import split
    datos = split.cargar()
    X_ent, y_ent = datos.entrenamiento
    X_val, y_val = datos.validacion
"""

from collections import namedtuple

import numpy as np

import preprocesamiento

SEMILLA = 23645
P_TRAIN = 0.70
P_VAL = 0.15

# Grupos de letras que el analisis exploratorio identifico como visualmente
# similares: el puno cerrado y los dedos extendidos. Los modelos se evaluan con
# atencion especial a estos grupos.
GRUPOS_SIMILARES = {
    "puno cerrado": ["M", "N", "S", "T"],
    "dedos extendidos": ["R", "U", "V", "W"],
}

Datos = namedtuple("Datos", "entrenamiento validacion prueba clases")


def indices(y, p_train=P_TRAIN, p_val=P_VAL, semilla=SEMILLA):
    """Devuelve (idx_ent, idx_val, idx_prueba) estratificados por clase.

    Dentro de cada clase baraja los indices con la semilla fija y corta en las
    proporciones pedidas, de modo que las tres particiones quedan balanceadas
    aunque alguna clase tuviera menos imagenes que las demas.
    """
    rng = np.random.default_rng(semilla)
    ent, val, prueba = [], [], []
    for clase in np.unique(y):
        idx = np.flatnonzero(y == clase)
        rng.shuffle(idx)
        corte_ent = int(len(idx) * p_train)
        corte_val = corte_ent + int(len(idx) * p_val)
        ent.append(idx[:corte_ent])
        val.append(idx[corte_ent:corte_val])
        prueba.append(idx[corte_val:])
    # Se ordenan para que el recorrido siga el orden original del dataset y no
    # dependa del orden en que se recorrieron las clases.
    return tuple(np.sort(np.concatenate(p)) for p in (ent, val, prueba))


def dividir(X, y, clases, **kwargs):
    """Parte (X, y) en las tres particiones y las envuelve en un Datos."""
    idx_ent, idx_val, idx_prueba = indices(y, **kwargs)
    return Datos(
        entrenamiento=(X[idx_ent], y[idx_ent]),
        validacion=(X[idx_val], y[idx_val]),
        prueba=(X[idx_prueba], y[idx_prueba]),
        clases=clases,
    )


def cargar(ruta=preprocesamiento.RUTA_SALIDA, **kwargs):
    """Lee el dataset procesado y lo devuelve ya partido.

    Atajo para los cuadernos de modelado: encadena cargar_procesado() (que
    normaliza a [0, 1]) con la particion estratificada.
    """
    X, y, clases = preprocesamiento.cargar_procesado(ruta)
    return dividir(X, y, clases, **kwargs)


def aplanar(X):
    """Convierte imagenes (n, 64, 64, 3) en vectores (n, 12288).

    El MLP y el Random Forest reciben las imagenes aplanadas; las CNN usan los
    tensores tal cual.
    """
    return np.asarray(X).reshape(len(X), -1)


def resumen(datos):
    """Texto con el tamano de cada particion y su balance entre clases."""
    lineas = []
    for nombre in ("entrenamiento", "validacion", "prueba"):
        _, y = getattr(datos, nombre)
        por_clase = np.bincount(y, minlength=len(datos.clases))
        rango = f"{por_clase.min()}-{por_clase.max()}" if por_clase.min() != por_clase.max() else str(por_clase.min())
        lineas.append(f"  {nombre:<14}: {len(y):>6,} imagenes  ({rango} por clase)")
    total = sum(len(getattr(datos, n)[1]) for n in ("entrenamiento", "validacion", "prueba"))
    lineas.append(f"  {'total':<14}: {total:>6,} imagenes  ({len(datos.clases)} clases)")
    return "\n".join(lineas)


if __name__ == "__main__":
    datos = cargar()
    print("Particion del dataset procesado:")
    print(resumen(datos))
