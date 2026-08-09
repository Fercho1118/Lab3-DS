# Reflexión de accesibilidad y sesgo

CC3084 Data Science, Universidad del Valle de Guatemala, Semestre II 2026.

Fernando Rueda - 23748

Este documento cubre el ejercicio 9, la reflexión sobre las limitaciones del dataset y qué haría falta
para llevar el prototipo a un caso de uso real como el de SignBridge. La lectura parte de un contraste
que atraviesa todo el laboratorio. El mejor modelo alcanza el 99.4% de exactitud sobre el conjunto de
prueba y el 100% sobre el set oficial de Kaggle, pero cuando lo probamos con fotos de nuestras propias
manos acierta 5 de 7 con las de Fernando Rueda y 4 de 7 con las de Fernando Hernández, un 64% entre las
catorce. Un modelo que en el papel parece casi perfecto pierde treinta y cinco puntos en cuanto ve una
mano nueva. Ese hueco es el tema central de esta reflexión.

## De dónde viene la brecha

El dataset tiene un sesgo de origen que ninguna arquitectura corrige. Las 87,000 imágenes son de una
sola persona, grabada en una sola sesión, con la misma mano, el mismo fondo y la misma iluminación. El
modelo no aprende cómo es la seña de la letra A en general, aprende cómo se ve esa mano concreta
haciendo la A en ese cuarto. Hay varias limitaciones concretas detrás de eso.

Una sola persona y un solo tono de piel. Todo lo que el modelo vio es una mano. No tiene forma de saber
que la misma seña se ve distinta en manos más grandes o más pequeñas, con otro tono de piel o con las
uñas pintadas. Un producto que solo funciona bien con la persona que grabó los datos no sirve como
traductor para el público.

Una sola iluminación. El dataset se grabó con una luz fija, así que el modelo nunca vio sombras
distintas ni contraluz. Por eso, cuando probamos el aumento de datos, el brillo y el contraste fueron
las transformaciones más valiosas, son las que simulan el escenario que más le falta. Aún así, con
fotos reales tomadas con otra luz, el modelo falla.

Un solo encuadre y un solo fondo. Las imágenes de Kaggle vienen recortadas a un cuadrado con la mano
centrada. Una foto de teléfono no se parece a eso, la mano ocupa una fracción del cuadro y el fondo es
otro. Se nota en dos cosas. Primera, al probar nuestras fotos, recortar la mano de cerca cambió las
predicciones, señal de que el modelo es sensible al encuadre y no solo a la seña. Segunda, y más
preocupante, un Random Forest sobre píxeles crudos igualó exactamente a la CNN básica sobre el conjunto
de prueba, 96.02% los dos, lo que sugiere que buena
parte del acierto viene de memorizar el patrón de píxeles del fondo y la posición típica de la mano, no
de entender la forma de la seña.

Los errores con nuestras fotos lo confirman. No son aleatorios. Aparecen las confusiones que el análisis
exploratorio ya anticipaba, M contra N y V contra K, pero también un error grueso como B a M con 89% de
confianza, que no son letras parecidas y solo se explica por el cambio de dominio, la mano, la luz y el
fondo son otros y el modelo pierde pie.

## Qué haría falta para un caso de uso real

La recomendación concreta, y la más importante, es cambiar cómo se arma el dataset antes que cambiar el
modelo. Para un producto como SignBridge hay que recolectar datos de muchas personas distintas, con
varios tonos de piel, tamaños de mano, fondos, iluminaciones y ángulos de cámara, e incluir las dos
manos. Y la evaluación tiene que ser por persona, no por imagen, apartando personas completas para la
prueba en lugar de repartir fotos casi idénticas entre entrenamiento y prueba, que es lo que infla los
números en este laboratorio.

Como paso complementario, antes de clasificar conviene detectar y recortar la mano automáticamente, para
que el modelo reciba siempre la mano centrada sin importar el encuadre de la foto ni el fondo. Eso
atacaría directamente la sensibilidad al encuadre que observamos y quitaría del medio la parte del fondo
que hoy el modelo aprovecha de más. Con esas dos medidas, datos diversos evaluados por persona y un
recorte de la mano previo, el prototipo dejaría de medir qué tan bien reconoce a una persona conocida y
empezaría a medir qué tan bien reconoce señas, que es lo que el producto necesita.
