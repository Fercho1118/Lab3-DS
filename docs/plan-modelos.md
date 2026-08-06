# Selección de modelos y plan de procesamiento

CC3084 Data Science, Universidad del Valle de Guatemala, Semestre II 2026.

Este documento fija qué modelos vamos a entrenar y comparar en la entrega
final, por qué esos, y cómo fluyen las imágenes desde el dataset crudo hasta
cada modelo.

## Modelos a usar

Entrenaremos cuatro modelos sobre el mismo dataset procesado y el mismo split,
para que la comparación sea justa: dos CNN, una red neuronal simple y un
algoritmo clásico como referencia.

### CNN 1: convolucional básica

Una CNN pequeña entrenada desde cero: 3 bloques de convolución 3x3 + ReLU +
max-pooling (32, 64 y 128 filtros), seguidos de una capa densa y softmax de 29
clases. Es la arquitectura natural para imágenes, las convoluciones detectan
bordes y formas locales sin importar en qué parte del cuadro esté la mano.
Sirve como punto de partida realista y para medir cuánto aporta la complejidad
extra del segundo modelo.

### CNN 2: convolucional con regularización y aumento de datos

La misma familia de arquitectura pero más profunda y con las técnicas que
suelen marcar la diferencia en generalización: batch normalization, dropout y
aumento de datos en entrenamiento (rotaciones leves, zoom y desplazamientos;
**no** espejo horizontal, porque ASL distingue la lateralidad de la mano). El
dataset viene de una sola persona sobre fondos similares, así que el riesgo
principal es memorizar el escenario en lugar de la seña; esta CNN ataca
exactamente ese riesgo y es nuestra candidata a mejor modelo.

### Red neuronal simple (MLP)

Un perceptrón multicapa: la imagen 64x64x3 aplanada a un vector de 12,288
valores, dos capas ocultas densas con ReLU y dropout, y softmax de 29 clases.
Al aplanar pierde toda la estructura espacial, por lo que esperamos que quede
por debajo de las CNN; ese contraste es justo lo que queremos cuantificar, es
la línea base de deep learning sin convoluciones.

### Otro algoritmo: Random Forest

Como referencia fuera de deep learning usaremos un Random Forest de
scikit-learn sobre los píxeles aplanados. La justificación de la elección:

- Da una **línea base honesta no neuronal**: si una CNN no supera con claridad
  a un bosque sobre píxeles crudos, la CNN no está aportando.
- Es robusto sin mucho ajuste (pocas perillas frente a un SVM, que exige
  calibrar kernel y C, y escala mal con 17,400 muestras de 12,288 dimensiones).
- Entrena rápido en CPU y da probabilidades por clase, lo que permite
  compararlo con las redes usando exactamente las mismas métricas.

## Plan de procesamiento de imágenes

El flujo completo, del dataset crudo a cada modelo:

1. **Descarga**: `src/asl_data.py` baja el ASL Alphabet con kagglehub al cache
   local (87,000 imágenes de 200x200, 29 clases).
2. **Preprocesamiento** (`src/preprocesamiento.py`, documentado en
   `docs/preprocesamiento.md`): submuestreo a 600 imágenes por clase con
   semilla fija, reducción a 64x64 con filtro Lanczos y almacenamiento en
   `data/procesado/asl_64x64_600.npz`.
3. **Carga y normalización**: los cuadernos de modelado llaman
   `preprocesamiento.cargar_procesado()`, que devuelve las imágenes como
   `float32` en [0, 1].
4. **Split**: sobre el dataset procesado se aplica la partición
   entrenamiento/validación/prueba definida en el análisis exploratorio,
   estratificada por clase y con semilla fija, de modo que los cuatro modelos
   ven exactamente las mismas imágenes en cada partición. El conjunto de prueba
   no se toca hasta la evaluación final.
5. **Entrada por modelo**:
   - CNN 1 y CNN 2 reciben los tensores 64x64x3 tal cual; la CNN 2 además
     aplica aumento de datos solo sobre el conjunto de entrenamiento.
   - El MLP y el Random Forest reciben las mismas imágenes aplanadas a
     vectores de 12,288 valores.
6. **Evaluación**: los cuatro modelos se comparan con exactitud, precisión,
   recall y F1 por clase sobre el mismo conjunto de prueba, con atención
   especial a los grupos de letras visualmente similares (M/N/S, U/V/R)
   identificados en el análisis exploratorio.
