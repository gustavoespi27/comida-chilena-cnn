# Pebre, catador de comida chilena

Aplicación web con **Streamlit** y **ONNX Runtime** que reconoce fotos de **34 comidas y tragos
típicos chilenos**. Si la foto no es de ninguno, lo dice en vez de inventar un plato.

Platos: alfajores, anticuchos, arrollado huaso, barros luco, caldillo de congrio, calzones rotos, carbonada, cazuela, ceviche, chacarero, charquicán, choripán, chorrillana, completo, curanto, empanada, empanada de queso, humitas, kuchen, leche asada, lomito, machas a la parmesana, milcao, mote con huesillo, paila marina, pastel de choclo, pastel de jaiba, pebre, pisco sour, porotos con riendas, porotos granados, sopaipilla, terremoto, tomaticán.

Nació como proyecto del curso *Machine Learning 2026* (INACAP), con una MobileNetV2 y 8 platos.
Notebooks y dataset original: https://github.com/gustavoespi27/comida-chilena-cnn

## Cómo funciona

1. **SigLIP 2** (`google/siglip2-base-patch16-224`, Google, licencia Apache 2.0) resume la foto en
   768 números. No se reentrena; sus pesos van comprimidos a 8 bits (coseno 0,9997 con el original).
2. Un **clasificador lineal propio** reparte el 100 % entre los 34 platos y una clase más, *ajena*,
   entrenada con otras comidas (pizza, sushi, hamburguesas...) y cosas que no son comida.

| Condición | Veredicto |
|---|---|
| P(ajena) llega a su umbral | no es del menú (no sugiere ningún plato) |
| el plato favorito pasa el umbral "segura" | seguro |
| lo demás | dudoso, con las 3 opciones más probables |

Los umbrales están en `evaluacion.json` y salen de validación cruzada: rechazar como máximo 2 % de
los platos reales, y equivocarse de plato al responder "seguro" en 1 % de las fotos como máximo.

## Resultados

Se entrenó con 2.683 fotos de platos y 1.883 fotos ajenas. En cada prueba se apartó cerca del
20 % de las fotos de platos (537) y 582 ajenas, con las fotos casi iguales siempre en el mismo lado
y con temas ajenos que el clasificador no vio al entrenar. Se repitió con cinco divisiones distintas:

| Medida | Promedio | Peor | Mejor |
|---|---|---|---|
| Acierta el plato | 97,6 % | 96,7 % | 98,3 % |
| El plato está entre las 3 primeras opciones | 99,9 % | 99,6 % | 100 % |
| Platos reales rechazados por error | 1,5 % | 3,2 % | 0,2 % |
| Responde "seguro" y se equivoca de plato | 0,9 % | 1,7 % | 0,4 % |
| Fotos ajenas rechazadas | 96,6 % | 95,4 % | 99,0 % |
| Fotos ajenas aceptadas como seguras | 2,6 % | 3,8 % | 0,9 % |

Con 130 fotos de prueba deterioradas a propósito, el acierto fue 97,7 % sin deteriorar y entre
92 % y 98,5 % con poca luz, sobreexpuestas, giradas, de cerca, de lejos o muy comprimidas. Lo que más
le cuesta son las fotos movidas: 88,5 %. El modelo publicado se reentrena con todas las fotos.

## Archivos

- `app.py`: interfaz. `platos.py`: textos de cada plato.
- `clasificador.py`: inferencia (no depende de Streamlit).
- `motor_siglip2.onnx`: SigLIP 2 comprimido (103 MB). No cambia al agregar platos.
- `clasificador_platos.npz`: pesos del clasificador y características de las fotos de entrenamiento.
- `class_names.json`, `evaluacion.json`: platos en orden, umbrales y resultados.
- `miniaturas/`, `ejemplos/`: fotos del dataset original de 8 platos. Las fotos de los 26 platos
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
- Confunde a veces platos parecidos: chacarero con lomito, empanada de pino con la de queso,
  curanto con paila marina, y cazuela con caldillo o carbonada.
- Algunas comidas ajenas casi iguales pasan como del menú: una crème brûlée como leche asada o un
  lomo saltado como chorrillana.
- Los 26 platos nuevos tienen entre 31 y 81 fotos cada uno, menos que los 8 originales.
