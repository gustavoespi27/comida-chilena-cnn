# Pebre, catador de comida chilena

Aplicación web con **Streamlit** y **ONNX Runtime** que reconoce fotos de **41 comidas y tragos
típicos chilenos**. Si la foto no es de ninguno, lo dice en vez de inventar un plato.

Platos: alfajores, anticuchos, arrollado huaso, as, barros jarpa, barros luco, caldillo de congrio, calzones rotos, carbonada, cazuela, ceviche, chacarero, charquicán, choripán, chorrillana, churrasco (otras combinaciones), churrasco a lo pobre, churrasco italiano, completo dinámico, completo italiano, completo tradicional, curanto, empanada, empanada de queso, humitas, kuchen, leche asada, lomito, machas a la parmesana, milcao, mote con huesillo, paila marina, pastel de choclo, pastel de jaiba, pebre, pisco sour, porotos con riendas, porotos granados, sopaipilla, terremoto, tomaticán.

Nació como proyecto del curso *Machine Learning 2026* (INACAP), con una MobileNetV2 y 8 platos.
Notebooks y dataset original: https://github.com/gustavoespi27/comida-chilena-cnn

## Cómo funciona

1. **SigLIP 2** (`google/siglip2-base-patch16-224`, Google, licencia Apache 2.0) resume la foto en
   768 números. No se reentrena; sus pesos van comprimidos a 8 bits (coseno 0,9997 con el original).
2. Un **clasificador lineal propio** reparte el 100 % entre los 41 platos y una clase más, *ajena*,
   entrenada con otras comidas (pizza, sushi, hamburguesas...) y cosas que no son comida.

| Condición | Veredicto |
|---|---|
| P(ajena) llega a su umbral | no es del menú (no sugiere ningún plato) |
| el plato favorito pasa el umbral "segura" | seguro |
| es un completo/as o un sánguche, pero no está claro el tipo | dice la familia y hacia cuál se inclina |
| lo demás | dudoso, con las 3 opciones más probables |

Los umbrales están en `evaluacion.json` y salen de validación cruzada: rechazar como máximo 2 % de
los platos reales, y equivocarse de plato al responder "seguro" en 1 % de las fotos como máximo
(2 % en completos y sánguches, que tienen su propio umbral).

### Cómo se separan los sánguches

| Tipo | Pan | Lo que lo define |
|---|---|---|
| Completo italiano | de completo | vienesa, tomate, palta y mayo |
| Completo dinámico | de completo | vienesa, palta y además chucrut o salsa americana |
| Completo tradicional | de completo | vienesa, tomate, chucrut o americana, sin palta |
| As | de completo | carne picada en vez de vienesa |
| Churrasco italiano | redondo o marraqueta | vacuno, tomate, palta y mayo |
| Chacarero | redondo o marraqueta | porotos verdes, tomate y ají verde |
| Lomito | redondo | cerdo |
| Barros Luco / Barros Jarpa | redondo o molde | queso derretido con carne / con jamón |
| Churrasco a lo pobre | redondo | huevo y cebolla fritos |
| Churrasco (otras combinaciones) | redondo o marraqueta | vacuno con otro relleno |

Sus fotos se etiquetaron una por una mirando los ingredientes (`scripts/etiquetas_sandwiches.json`),
porque el nombre con que aparecen en la web no es confiable.

## Resultados

Se entrenó con 3.072 fotos de platos y 1.966 fotos ajenas. En cada prueba se apartó cerca del 20 %
de las fotos de platos (615) y 602 ajenas. Las fotos casi iguales o de la misma página web quedan
siempre en el mismo lado. Se repitió con cinco divisiones distintas:

| Medida | Promedio | Peor | Mejor |
|---|---|---|---|
| Acierta el plato exacto (41 opciones) | 95,2 % | 93,7 % | 96,3 % |
| El plato está entre las 3 primeras opciones | 99,7 % | 99,4 % | 100 % |
| Platos reales rechazados por error | 1,8 % | 2,3 % | 1,3 % |
| Responde "seguro" y se equivoca de plato | 1,1 % | 1,5 % | 0,5 % |
| Fotos ajenas rechazadas | 96,1 % | 95,2 % | 97,0 % |
| Fotos ajenas aceptadas como seguras | 2,6 % | 3,2 % | 1,7 % |
| **Completos y sánguches:** distingue uno del otro | 100 % | 100 % | 100 % |
| **Completos y sánguches:** acierta el tipo exacto | 90,1 % | 87,3 % | 92,5 % |
| **Completos y sánguches:** "seguro" y equivocado | 1,6 % | 3,4 % | 0 % |

Con 130 fotos de prueba deterioradas a propósito, el acierto fue 93,1 % sin deteriorar, entre 85 % y
95 % con poca luz, giradas, de cerca, de lejos o muy comprimidas, y 79 % con fotos movidas. El modelo
publicado se reentrena con todas las fotos.

## Archivos

- `app.py`: interfaz. `platos.py`: textos de cada plato.
- `clasificador.py`: inferencia (no depende de Streamlit).
- `motor_siglip2.onnx`: SigLIP 2 comprimido (103 MB). No cambia al agregar platos.
- `clasificador_platos.npz`: pesos del clasificador y características de las fotos de entrenamiento.
- `class_names.json`, `evaluacion.json`: platos en orden, umbrales y resultados.
- `miniaturas/`, `ejemplos/`: fotos del dataset original de 8 platos. Las fotos de los platos
  nuevos no se publican: vienen de la web y se usaron solo para entrenar, con fines académicos.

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

- Las fotos de entrenamiento y de prueba vienen de internet. Falta medirlo con fotos propias de celular.
- Lo más difícil: el completo dinámico (el chucrut suele quedar tapado y lo confunde con el italiano),
  el lomito con el churrasco (cerdo o vacuno) y el churrasco con otras combinaciones.
- El as tiene solo 20 fotos y el dinámico 25: son los que más ganarían con fotos nuevas.
- Algunas comidas ajenas casi iguales pasan como del menú: una crème brûlée como leche asada o un
  lomo saltado como chorrillana.
