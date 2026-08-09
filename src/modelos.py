"""Arquitecturas de red y utilidades de entrenamiento.

Los cuadernos de modelado arman aqui sus redes para que las arquitecturas
queden versionadas como codigo y no enterradas en celdas de un cuaderno. El
entrenamiento comparte una sola funcion, asi las comparaciones entre modelos no
mezclan diferencias de optimizador, tamano de lote o criterio de parada.

Todos los modelos usan Adam, entropia cruzada categorica dispersa (las
etiquetas son indices de clase, no vectores one-hot) y parada temprana sobre la
perdida de validacion.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEMILLA = 23645
LADO = 64
CANALES = 3

EPOCAS = 20
LOTE = 64
PACIENCIA = 4

RUTA_MODELOS = Path(__file__).resolve().parent.parent / "models"


def fijar_semilla(semilla=SEMILLA):
    """Fija la semilla de Keras para que la inicializacion sea reproducible."""
    keras.utils.set_random_seed(semilla)


def construir_aumento(rotacion=0.05, zoom=0.10, traslacion=0.10, brillo=0.15, contraste=0.15):
    """Capas de aumento de datos, pensadas para senas de mano.

    Solo se aplican durante el entrenamiento; en validacion y prueba las capas
    dejan pasar la imagen sin tocarla, que es lo que queremos para medir.

    La eleccion de transformaciones **no es la lista por defecto**, es
    especifica del problema. Una sena de ASL es un gesto con lateralidad y con
    una orientacion que forma parte de su significado, asi que:

    - Rotacion leve (+-18 grados) y traslacion del 10%: la mano no siempre esta
      perfectamente centrada ni vertical frente a la camara. Rotar mucho mas
      seria irreal, nadie firma de lado.
    - Zoom del 10%: simula que la persona este mas cerca o mas lejos.
    - Brillo y contraste: es la transformacion mas valiosa aqui, porque el
      dataset completo se grabo con una sola iluminacion y ese es justamente el
      escenario que el modelo no ha visto.
    - **Nada de espejo horizontal.** Ver la discusion en el cuaderno del
      ejercicio 7: reflejar una sena la convierte en la sena de la otra mano,
      y en varios casos en otra letra distinta.

    El relleno de rotacion y traslacion es "nearest" (extiende el pixel del
    borde) y no el "reflect" por defecto, que al espejar el borde puede inventar
    dedos donde no hay.
    """
    return keras.Sequential(
        [
            layers.RandomRotation(rotacion, fill_mode="nearest"),
            layers.RandomTranslation(traslacion, traslacion, fill_mode="nearest"),
            layers.RandomZoom(zoom, fill_mode="nearest"),
            # El contraste va antes que el brillo a proposito: RandomContrast no
            # recorta su salida y RandomBrightness si, asi la imagen sale del
            # aumento garantizada dentro de [0, 1], igual que entro.
            layers.RandomContrast(contraste),
            layers.RandomBrightness(brillo, value_range=(0.0, 1.0)),
        ],
        name="aumento",
    )


def construir_cnn_basica(n_clases, lado=LADO, canales=CANALES, aumento=None):
    """CNN pequena entrenada desde cero: tres bloques convolucionales.

    Cada bloque es convolucion 3x3 + ReLU + max-pooling, con 32, 64 y 128
    filtros. El numero de filtros crece conforme el mapa se encoge: las
    primeras capas detectan bordes y esquinas, que son pocos patrones
    distintos, y las ultimas combinan esos bordes en formas de dedos y manos,
    que son muchos mas. El max-pooling reduce a la mitad el lado en cada bloque
    (64 -> 32 -> 16 -> 8), lo que da cierta tolerancia a que la mano no este
    siempre en el mismo punto del cuadro.

    Cierra con una capa densa de 128 unidades y softmax de n_clases. Es el
    punto de partida del laboratorio: sirve para medir cuanto aporta despues la
    regularizacion y el aumento de datos de la segunda CNN.
    """
    return keras.Sequential(
        [
            keras.Input(shape=(lado, lado, canales)),
            *([aumento] if aumento is not None else []),
            layers.Conv2D(32, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Conv2D(128, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dense(n_clases, activation="softmax"),
        ],
        name="cnn_basica",
    )


def construir_cnn_regularizada(
    n_clases,
    filtros=(32, 64, 128),
    dropout=0.3,
    densa=128,
    usar_gap=True,
    lado=LADO,
    canales=CANALES,
    aumento=None,
):
    """CNN mas profunda con batch normalization y dropout.

    Tres diferencias frente a la CNN basica, cada una atacando un problema
    concreto que se vio al entrenarla:

    - **Dos convoluciones por bloque** en vez de una. Dos capas 3x3 seguidas
      ven la misma region que una 5x5 pero con menos parametros y una no
      linealidad extra en medio, lo que ayuda con detalles finos como cuantos
      dedos hay extendidos.
    - **Batch normalization** despues de cada convolucion. Renormaliza las
      activaciones en cada lote, lo que estabiliza el entrenamiento, permite
      tasas de aprendizaje mas altas y de paso regulariza un poco.
    - **Dropout** al final de cada bloque y antes de la salida: apaga una
      fraccion de las unidades en cada paso, forzando a la red a no depender
      de un detalle unico.

    Con usar_gap=True el clasificador cierra con global average pooling en vez
    de Flatten. En la CNN basica el 92% de los parametros estaba en la capa
    densa posterior al Flatten, que es justo donde vivia el sobreajuste; el
    average pooling colapsa cada mapa a un solo numero y elimina esa capa
    gigante casi por completo.
    """
    modelo = keras.Sequential(name="cnn_regularizada")
    modelo.add(keras.Input(shape=(lado, lado, canales)))
    if aumento is not None:
        modelo.add(aumento)
    for n in filtros:
        for _ in range(2):
            modelo.add(layers.Conv2D(n, 3, padding="same", use_bias=False))
            modelo.add(layers.BatchNormalization())
            modelo.add(layers.Activation("relu"))
        modelo.add(layers.MaxPooling2D())
        modelo.add(layers.Dropout(dropout))
    modelo.add(layers.GlobalAveragePooling2D() if usar_gap else layers.Flatten())
    modelo.add(layers.Dense(densa, use_bias=False))
    modelo.add(layers.BatchNormalization())
    modelo.add(layers.Activation("relu"))
    modelo.add(layers.Dropout(dropout))
    modelo.add(layers.Dense(n_clases, activation="softmax"))
    return modelo


def compilar(modelo, tasa=1e-3):
    """Compila con Adam y entropia cruzada categorica dispersa."""
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=tasa),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def entrenar(modelo, datos, epocas=EPOCAS, lote=LOTE, paciencia=PACIENCIA, verbose=2):
    """Entrena sobre la particion de entrenamiento validando en la de validacion.

    Usa parada temprana sobre la perdida de validacion y restaura los pesos de
    la mejor epoca, no los de la ultima: si el modelo empieza a sobreajustar,
    nos quedamos con el punto donde generalizaba mejor. El conjunto de prueba
    no se toca aqui, solo en la evaluacion final.
    """
    X_ent, y_ent = datos.entrenamiento
    X_val, y_val = datos.validacion
    parada = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=paciencia, restore_best_weights=True
    )
    return modelo.fit(
        X_ent,
        y_ent,
        validation_data=(X_val, y_val),
        epochs=epocas,
        batch_size=lote,
        callbacks=[parada],
        verbose=verbose,
    )


def graficar_curvas(historial, titulo="Curvas de entrenamiento"):
    """Dibuja exactitud y perdida por epoca, entrenamiento contra validacion.

    La distancia entre las dos curvas es la lectura de sobreajuste: si la de
    entrenamiento sigue subiendo mientras la de validacion se estanca, el
    modelo esta memorizando.
    """
    h = historial.history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    epocas = range(1, len(h["loss"]) + 1)

    ax1.plot(epocas, h["accuracy"], label="entrenamiento")
    ax1.plot(epocas, h["val_accuracy"], label="validacion")
    ax1.set_title("Exactitud")
    ax2.plot(epocas, h["loss"], label="entrenamiento")
    ax2.plot(epocas, h["val_loss"], label="validacion")
    ax2.set_title("Perdida")
    for ax in (ax1, ax2):
        ax.set_xlabel("epoca")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.suptitle(titulo)
    fig.tight_layout()
    return fig


def parametros(modelo):
    """Numero de parametros entrenables, para comparar el tamano de los modelos."""
    return int(sum(tf.size(p).numpy() for p in modelo.trainable_weights))


def guardar(modelo, nombre, ruta=RUTA_MODELOS):
    """Guarda el modelo entrenado en models/<nombre>.keras (fuera de git)."""
    ruta.mkdir(parents=True, exist_ok=True)
    destino = ruta / f"{nombre}.keras"
    modelo.save(destino)
    return destino


def construir_mlp(n_clases, capas=(512, 256), dropout=0.3, lado=LADO, canales=CANALES, aumento=None):
    """Red neuronal simple: la imagen aplanada pasa por capas densas.

    A diferencia de las CNN, aplana la imagen 64x64x3 a un vector de 12,288
    valores y con eso pierde toda la estructura espacial, un pixel vecino deja
    de saberse vecino. Es la linea base de deep learning sin convoluciones, y el
    contraste con las CNN mide cuanto aporta explotar que la entrada es una
    imagen y no un vector cualquiera.

    Cada capa oculta es densa con batch normalization, ReLU y dropout. La batch
    normalization es la que permite que la red aprenda: sin ella, una densa sobre
    los 12,288 pixeles crudos se estanca en el azar, porque la suma de tantas
    entradas satura las activaciones desde el inicio; normalizando las entradas y
    cada capa el entrenamiento avanza. El parametro aumento permite prepender las
    mismas capas de aumento de datos de las CNN antes del Flatten, para el
    reentrenamiento del ejercicio 7.
    """
    modelo = keras.Sequential(name="mlp")
    modelo.add(keras.Input(shape=(lado, lado, canales)))
    if aumento is not None:
        modelo.add(aumento)
    modelo.add(layers.Flatten())
    modelo.add(layers.BatchNormalization())  # normaliza los 12,288 pixeles de entrada
    for n in capas:
        modelo.add(layers.Dense(n, use_bias=False))
        modelo.add(layers.BatchNormalization())
        modelo.add(layers.Activation("relu"))
        modelo.add(layers.Dropout(dropout))
    modelo.add(layers.Dense(n_clases, activation="softmax"))
    return modelo
