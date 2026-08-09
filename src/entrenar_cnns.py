"""Entrena y guarda las tres CNN del laboratorio con sus metricas de prueba.

Las CNN son trabajo de Fernando Hernandez (cuadernos modelo-cnn1, modelo-cnn2 y
aumento-datos-cnn). Este script reproduce los tres modelos elegidos y los guarda
en models/ para que los cuadernos de prueba con senas propias y de comparacion
final puedan cargarlos sin volver a entrenar. Los modelos no se versionan en git.

  python src/entrenar_cnns.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
import split
import modelos
import evaluacion


def entrenar_y_guardar(nombre, construir, epocas, paciencia, datos, clases):
    modelos.fijar_semilla()
    modelo = modelos.compilar(construir())
    modelos.entrenar(modelo, datos, epocas=epocas, paciencia=paciencia, verbose=2)
    modelos.guardar(modelo, nombre)
    m, _ = evaluacion.evaluar(modelo, *datos.prueba, clases, nombre=f"{nombre} (prueba)")
    np.savez(modelos.RUTA_MODELOS / f"metricas_{nombre}.npz", **m)
    return modelo, m


def main():
    datos = split.cargar()
    clases = datos.clases
    n = len(clases)
    aumento = modelos.construir_aumento

    entrenar_y_guardar("cnn1_basica",
                       lambda: modelos.construir_cnn_basica(n),
                       epocas=25, paciencia=5, datos=datos, clases=clases)
    entrenar_y_guardar("cnn2_regularizada",
                       lambda: modelos.construir_cnn_regularizada(n, usar_gap=False),
                       epocas=30, paciencia=5, datos=datos, clases=clases)
    cnn2_aug, _ = entrenar_y_guardar(
        "cnn2_aumento",
        lambda: modelos.construir_cnn_regularizada(n, usar_gap=False, aumento=aumento()),
        epocas=45, paciencia=6, datos=datos, clases=clases)

    # El cuaderno de prueba con senas propias carga las metricas de validacion de
    # la mejor CNN desde este .npy, asi que lo dejamos escrito aqui tambien.
    m_val, _ = evaluacion.evaluar(cnn2_aug, *datos.validacion, clases, mostrar=False)
    np.save(modelos.RUTA_MODELOS / "cnn2_aumento_metricas.npy", m_val, allow_pickle=True)

    print("\nLas tres CNN quedaron guardadas en", modelos.RUTA_MODELOS)


if __name__ == "__main__":
    main()
