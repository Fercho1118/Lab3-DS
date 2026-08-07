# Fotografías de señas del grupo

Este directorio contiene las fotografías del ejercicio 8: señas hechas por los integrantes del grupo,
usadas para evaluar el mejor modelo con imágenes ajenas al dataset de Kaggle.

Cada integrante tiene su propio directorio y aporta un mínimo de 5 letras distintas:

```
fotos/fernando-hernandez/
fotos/fernando-rueda/
```

## Convención de nombres

El nombre del archivo codifica la etiqueta contra la cual se compara la predicción. Los formatos que
reconoce `src/inferencia.py` son:

```
A.jpg        una toma de la letra A
A_1.jpg      varias tomas de la misma letra
A_2.jpg
space_1.jpg  las clases space, nothing y del usan su nombre completo
```

## Criterios de captura

Las fotografías buscan parecerse a lo que vería el producto de SignBridge, no a las imágenes del
dataset:

- **Mano derecha**, que es como está grabado el dataset. Una mano izquierda constituye una seña
  distinta para el modelo, por la misma razón que llevó a descartar el espejo horizontal en el aumento
  de datos.
- **Mano centrada y ocupando buena parte del cuadro**, ya que el pipeline recorta al cuadrado centrado
  y lo que queda en las orillas se pierde.
- **Fondo despejado e iluminación de habitación.** No se busca imitar el fondo ni la luz del dataset;
  esa falta de coincidencia es justamente lo que el ejercicio pretende medir.
- **Formato JPG o PNG**, en cualquier resolución. El pipeline las reduce a 64x64.
