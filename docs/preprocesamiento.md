# Preprocesamiento del dataset ASL Alphabet

CC3084 Data Science, Universidad del Valle de Guatemala, Semestre II 2026.

El pipeline vive en `src/preprocesamiento.py` y se corre desde
`notebooks/preprocesamiento-asl.ipynb` (o con `python src/preprocesamiento.py`).
Convierte las 87,000 imágenes crudas de 200x200 en un dataset procesado de
17,400 imágenes de 64x64 con píxeles en [0, 1], guardado en
`data/procesado/asl_64x64_600.npz`. Aquí se documenta cada paso y por qué se
tomó cada decisión.

## 1. Submuestreo: 600 imágenes por clase

El dataset trae 3,000 imágenes por clase, muchas de ellas cuadros consecutivos
del mismo video, por lo que hay bastante redundancia entre muestras de una misma
clase. Para el prototipo tomamos 600 imágenes por clase (17,400 en total, el 20%
del dataset), suficiente variabilidad para entrenar y validar sin que cada
experimento tarde horas.

- La selección es **aleatoria con semilla fija** (23645), así que el subconjunto
  es siempre el mismo y cualquier resultado se puede reproducir.
- La semilla se combina con el nombre de cada clase, de modo que cada clase
  tiene su propia selección independiente pero determinista.
- Al tomar exactamente 600 por clase el dataset procesado queda **balanceado por
  construcción**: ninguna letra domina el entrenamiento y la exactitud global no
  queda sesgada hacia clases sobrerrepresentadas.

## 2. Reducción de 200x200 a 64x64

Cada imagen pasa de 200x200x3 (120,000 valores) a 64x64x3 (12,288 valores),
casi diez veces menos entrada para los modelos. A 64x64 se pierde textura fina
de la piel, pero la forma de la mano y la posición de los dedos, que es lo que
distingue una letra de otra, se conservan bien; la verificación visual está en
el cuaderno de preprocesamiento.

### Filtro aplicado: Lanczos

La reducción se hace con el filtro **Lanczos** de Pillow (`Image.LANCZOS`), un
filtro de remuestreo con antialiasing. Reducir una imagen a menos de un tercio
de su lado equivale a submuestrearla, y hacerlo sin filtrar (como con
`NEAREST`) produce aliasing: bordes dentados y patrones falsos justo en los
contornos de los dedos, que son la señal más importante para distinguir letras
parecidas como M/N o U/V. Lanczos primero atenúa las frecuencias altas que la
resolución destino no puede representar y luego submuestrea, así los bordes
quedan suaves y fieles a la forma original. Es más costoso que un filtro
bilineal, pero el preprocesamiento se corre una sola vez, así que conviene
pagar ese costo aquí y no en calidad de datos.

Antes de reducir, cada imagen se convierte a **RGB** con Pillow para garantizar
que todas tengan exactamente 3 canales, aunque alguna venga en otro modo.

No aplicamos otros filtros (escala de grises, ecualización, detección de
bordes): el color y la iluminación natural aportan contraste entre mano y
fondo, y las CNN aprenden sus propios detectores de bordes; preferimos darles
la imagen lo menos manipulada posible.

## 3. Normalización a [0, 1]

Los píxeles crudos son enteros en [0, 255]. Los modelos los reciben como
`float32` en [0, 1] (división entre 255). Las redes neuronales entrenan mejor
con entradas pequeñas y centradas cerca del rango de inicialización de los
pesos: con valores hasta 255 los gradientes se disparan y el entrenamiento se
vuelve inestable o exige tasas de aprendizaje minúsculas. Normalizar también
deja a todas las imágenes en la misma escala sin importar su exposición
original.

## Formato de almacenamiento

El `.npz` comprimido guarda tres arreglos: `X` con las imágenes, `y` con el
índice de clase de cada una y `clases` con los nombres en el orden que codifica
`y`.

Una decisión de ingeniería: en disco `X` se guarda como **uint8** y la
normalización la aplica `cargar_procesado()` al leer el archivo. Guardar los
flotantes normalizados ocuparía 4 bytes por píxel en lugar de 1 (unos 850 MB en
vez de ~200 MB) sin aportar información, porque la división entre 255 es
reversible. Para los cuadernos de modelado esto es transparente:
`preprocesamiento.cargar_procesado()` siempre devuelve `float32` en [0, 1].

El archivo procesado queda en `data/`, que está en `.gitignore` igual que el
dataset crudo: en git se versiona el código que lo genera, no los datos.
