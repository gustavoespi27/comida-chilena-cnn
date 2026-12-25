# Pebre, catador de comida chilena

Aplicación web con **Streamlit** y **ONNX Runtime** que reconoce fotos de 8 platos
típicos chilenos: cazuela, chacarero, completo, empanada, humitas, mote con huesillo,
pastel de choclo y sopaipilla. Si la foto no es de ninguno de ellos, lo dice en vez de
inventar un plato.

Proyecto del curso *Machine Learning 2026* (INACAP). Notebooks y dataset:
https://github.com/gustavoespi27/comida-chilena-cnn

## Origen del modelo

- **NB05:** entrenamiento con *Transfer Learning* (MobileNetV2 preentrenada en ImageNet
  + *fine-tuning* de las últimas 30 capas), 1.074 fotos, división 80/20 con semilla 42.
- **NB07:** exportación del modelo original a ONNX y verificación contra Keras.
- **NB08:** esta aplicación y su despliegue.

## Qué muestra

- El plato, con un veredicto en tres niveles: **seguro**, **dudoso** o **no es de mi recetario**.
- Las 3 probabilidades más altas, una descripción y un dato del plato.
- Un medidor de cuánto se parece la foto a las del entrenamiento.
- La foto de entrenamiento más parecida, para entender por qué decidió así.
- Acepta JPG, JFIF, PNG, WEBP, BMP, GIF, TIFF y HEIC (fotos de iPhone).
- Tres formas de entregar la foto: subirla, sacarla con la cámara o elegir un ejemplo
  de validación (fotos que el modelo no vio al entrenar).

## Cómo detecta fotos ajenas al dataset

El softmax siempre reparte el 100 % entre los 8 platos, aunque la foto sea de un perro,
así que la confianza sola no sirve. La app usa además las **1.280 características** que
la red calcula antes de la capa final (salida del `GlobalAveragePooling`) y busca la foto
de entrenamiento más parecida (**kNN con k = 1, similitud coseno**).

| Parecido con la foto más cercana | Veredicto |
|---|---|
| bajo el umbral del 95 % de validación (≈ 65 %) | no corresponde al dataset (no sugiere ningún plato) |
| entre ese umbral y el del 85 % (≈ 69 %), o confianza softmax < 60 % | dudoso |
| sobre ≈ 69 % y confianza ≥ 60 % | seguro |

**Rescate:** si el parecido queda bajo ≈ 65 % pero es de al menos 60 %, la confianza softmax
es ≥ 80 % y la foto de entrenamiento más parecida es del mismo plato que predice el
softmax, la foto se marca como **dudosa** en vez de rechazarse. Esto evita descartar platos
reales hechos en casa (por ejemplo, sopaipillas nortinas). En validación, las 11 fotos reales
que se rechazaban estaban bien clasificadas; el rescate recupera 6 de ellas sin errores.

Evaluación con 96 fotos que no son comida y 96 de otras comidas (pizza, sushi, ramen,
hamburguesa, etc., de Wikimedia Commons):

| Grupo | Rechazadas | Dudosas | Seguras |
|---|---|---|---|
| No son comida | 100 % | 0 % | 0 % |
| Otras comidas | 59 % | 33 % | 7 % |
| Validación (platos reales) | 5 % por diseño | | |

Se compararon también k = 5, 10 y 20, Mahalanobis, energía, confianza softmax y las
características del MobileNetV2 sin *fine-tuning*. El vecino más cercano tuvo el mejor AUC (0,94);
algunas variantes rechazaron más comidas ajenas (hasta 69 %), una diferencia chica con 96 fotos.
Las comidas parecidas (una hamburguesa frente a un chacarero) son el caso difícil, porque
el *fine-tuning* enseñó a la red a fijarse solo en lo que distingue a los 8 platos.

Los umbrales y la referencia se generan con `scripts/preparar_deteccion_ood.py` del
repositorio de los notebooks.

## Contrato de inferencia

Imagen RGB (con la rotación EXIF aplicada), redimensionada a 224 × 224 (bilineal), tensor
float32 con valores de 0 a 255 (**sin dividir entre 255**: el modelo aplica
`preprocess_input` de MobileNetV2 por dentro). Salidas: `probabilidades` [lote, 8],
`caracteristicas` [lote, 1280] y `logits` [lote, 8]. Orden de las clases: `cazuela`,
`chacarero`, `completo`, `empanada`, `humitas`, `mote_con_huesillo`, `pastel_de_choclo`,
`sopaipilla`.

## Archivos

- `app.py`: interfaz.
- `clasificador.py`: inferencia y detección de fotos ajenas (no depende de Streamlit).
- `platos.py`: textos de cada plato.
- `modelo_cnn.onnx`: MobileNetV2 exportada desde el NB07, con las salidas extra.
- `referencia_ood.npz`: características de las 860 fotos de entrenamiento.
- `deteccion_ood.json`: umbrales y resultados de la evaluación.
- `miniaturas/`, `ejemplos/`: fotos de entrenamiento reducidas y un ejemplo de validación por plato.
- `class_names.json`, `model_contract.json`: clases y contrato de entrada y salida.
- `.streamlit/config.toml`: colores de la app.

## Ejecutar localmente

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Probar desde el celular en la misma red wifi

```bash
streamlit run app.py
```

Streamlit muestra una *Network URL* (por ejemplo `http://192.168.1.20:8501`): ábrela en el
celular conectado al mismo wifi. Por `http` el navegador del celular bloquea la cámara
integrada de la app, pero el botón **Subir foto** igual deja sacar la foto con la cámara.
Si no carga, hay que permitir Python en el firewall de Windows.

## Despliegue

En https://share.streamlit.io: entrar con GitHub → *Create app* → repositorio
`gustavoespi27/comida-chilena-app`, rama `main`, archivo `app.py` → *Deploy*. Queda una
dirección `https://….streamlit.app` con HTTPS, que funciona en el celular con cámara.

La app está pensada para celular: en pantallas angostas el veredicto va antes que la foto,
los ejemplos son botones grandes y la galería de platos queda en dos columnas.

## Limitaciones

- Solo conoce 8 platos. Con otras comidas parecidas a veces cree reconocer uno (7 % de los casos probados).
- Se entrenó con fotos de internet; puede fallar con fotos muy distintas (mala luz, plato a medio comer).
- La confianza softmax no garantiza exactitud.
