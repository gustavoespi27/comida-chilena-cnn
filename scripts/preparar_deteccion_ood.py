"""Prepara la detección de fotos que no son de los 8 platos (fuera de distribución, OOD).

Idea: el MobileNetV2 del NB05 resume cada foto en un vector de 1280 características
(salida del GlobalAveragePooling). Las fotos de los 8 platos quedan cerca de fotos de
entrenamiento; una foto de un perro o de una pizza queda lejos. Se mide esa distancia
con el vecino más cercano (kNN con k = 1, similitud coseno). Se probaron k = 5, 10 y 20,
Mahalanobis, energía y la confianza softmax: el vecino más cercano separó mejor (AUC 0,94
con otras comidas y 1,00 con fotos que no son comida).

Pasos:
1. Agrega al ONNX dos salidas más ("caracteristicas" y "logits"), sin cambiar "probabilidades".
2. Calcula las características de la misma división 80/20 (semilla 42) del NB05.
3. Fija los umbrales con la validación: sobre el del 95 % la foto se rechaza; entre el del
   85 % y el del 95 % la app avisa que tiene dudas.
4. Guarda miniaturas de las fotos de entrenamiento, para mostrar la más parecida.
5. Si se pasa una carpeta con fotos que no son de los platos, mide cuántas rechaza.

Uso:
    python scripts/preparar_deteccion_ood.py [carpeta_fotos_ajenas]
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
APP = RAIZ / "app"
MODELO = APP / "modelo_cnn.onnx"
K = 1                 # se mira la foto de entrenamiento más parecida
COBERTURA = 0.95      # fracción de fotos reales de los platos que no se rechaza
COBERTURA_SEGURA = 0.85  # bajo este umbral la app responde sin dudas
MINIATURA = 160       # lado mayor de las miniaturas, en píxeles
SALIDAS_EXTRA = {
    "caracteristicas": "mobilenetv2_comida_chilena_1/global_average_pooling2d_1/Mean_Squeeze__654:0",
    "logits": "mobilenetv2_comida_chilena_1/dense_1/BiasAdd:0",
}


def agregar_salidas(ruta):
    modelo = onnx.load(str(ruta))
    grafo = modelo.graph
    existentes = {o.name for o in grafo.output}
    if set(SALIDAS_EXTRA) <= existentes:
        return
    for nombre, tensor in SALIDAS_EXTRA.items():
        if nombre in existentes:
            continue
        # Identity con nombre corto: la app pide las salidas por nombre.
        grafo.node.append(onnx.helper.make_node("Identity", [tensor], [nombre]))
        ancho = 1280 if nombre == "caracteristicas" else 8
        grafo.output.append(onnx.helper.make_tensor_value_info(
            nombre, onnx.TensorProto.FLOAT, ["lote", ancho]))
    onnx.checker.check_model(modelo)
    onnx.save(modelo, str(ruta))
    print("Salidas agregadas al ONNX:", list(SALIDAS_EXTRA))


def preparar(ruta):
    # Mismo contrato que la app: RGB, 224 x 224 bilineal, float32 de 0 a 255.
    imagen = Image.open(ruta).convert("RGB").resize((224, 224), Image.BILINEAR)
    return np.asarray(imagen, dtype=np.float32)


def caracteristicas(sesion, rutas, lote=32):
    feats, probs = [], []
    for i in range(0, len(rutas), lote):
        x = np.stack([preparar(r) for r in rutas[i:i + lote]])
        p, f = sesion.run(["probabilidades", "caracteristicas"], {"input": x})
        feats.append(f)
        probs.append(p)
    f = np.concatenate(feats)
    return f / np.linalg.norm(f, axis=1, keepdims=True), np.concatenate(probs)


def distancia_knn(f, referencia, k=K):
    sim = f @ referencia.T
    return 1.0 - np.sort(sim, axis=1)[:, -k]


def main():
    agregar_salidas(MODELO)
    sesion = ort.InferenceSession(str(MODELO), providers=["CPUExecutionProvider"])

    kw = dict(validation_split=0.20, seed=42, image_size=(224, 224), batch_size=64, shuffle=True)
    datos = RAIZ / "dataset_comida_chilena"
    train = tf.keras.utils.image_dataset_from_directory(str(datos), subset="training", **kw)
    val = tf.keras.utils.image_dataset_from_directory(str(datos), subset="validation", **kw)
    clases = train.class_names

    def etiquetas(rutas):
        return np.array([clases.index(Path(r).parent.name) for r in rutas])

    f_train, _ = caracteristicas(sesion, train.file_paths)
    f_val, p_val = caracteristicas(sesion, val.file_paths)
    y_train, y_val = etiquetas(train.file_paths), etiquetas(val.file_paths)

    d_val = distancia_knn(f_val, f_train)
    umbral = float(np.quantile(d_val, COBERTURA))
    umbral_seguro = float(np.quantile(d_val, COBERTURA_SEGURA))
    print(f"Validación: accuracy {np.mean(p_val.argmax(1) == y_val):.3f}, "
          f"umbrales kNN (k={K}): seguro {umbral_seguro:.4f}, rechazo {umbral:.4f}")

    nombres = [f"{Path(r).parent.name}/{Path(r).name}" for r in train.file_paths]
    np.savez_compressed(APP / "referencia_ood.npz", caracteristicas=f_train.astype(np.float16),
                        etiquetas=y_train.astype(np.int8), archivos=np.array(nombres))
    for ruta, nombre in zip(train.file_paths, nombres):
        destino = APP / "miniaturas" / nombre
        destino.parent.mkdir(parents=True, exist_ok=True)
        imagen = Image.open(ruta).convert("RGB")
        imagen.thumbnail((MINIATURA, MINIATURA))
        imagen.save(destino, quality=75)
    # Un ejemplo por plato para la app, tomado de validación (fotos que el modelo no vio al
    # entrenar): la primera bien clasificada y con distancia bajo el umbral seguro.
    ejemplos = APP / "ejemplos"
    ejemplos.mkdir(exist_ok=True)
    for c, clase in enumerate(clases):
        ok = [i for i in range(len(y_val))
              if y_val[i] == c and p_val[i].argmax() == c and d_val[i] <= umbral_seguro]
        imagen = Image.open(val.file_paths[ok[0]]).convert("RGB")
        imagen.thumbnail((640, 640))
        imagen.save(ejemplos / f"{clase}.jpg", quality=85)

    config = {
        "metodo": "kNN coseno sobre las 1280 características del GlobalAveragePooling (MobileNetV2, NB05)",
        "k": K,
        "umbral_distancia": round(umbral, 5),
        "cobertura_validacion": COBERTURA,
        "umbral_seguro": round(umbral_seguro, 5),
        "cobertura_segura": COBERTURA_SEGURA,
        "accuracy_validacion": round(float(np.mean(p_val.argmax(1) == y_val)), 4),
        "referencias": int(len(f_train)),
        "distancia_validacion": {"mediana": round(float(np.median(d_val)), 5),
                                 "p99": round(float(np.quantile(d_val, 0.99)), 5)},
    }

    if len(sys.argv) > 1:
        ajenas = sorted(p for p in Path(sys.argv[1]).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        f_ood, p_ood = caracteristicas(sesion, ajenas)
        d_ood = distancia_knn(f_ood, f_train)
        rechazo = {}
        for grupo in sorted({p.parent.name for p in ajenas}):
            m = np.array([p.parent.name == grupo for p in ajenas])
            rechazo[grupo] = round(float(np.mean(d_ood[m] > umbral)), 3)
            print(f"  {grupo}: {m.sum()} fotos, rechazadas {rechazo[grupo]:.1%}, "
                  f"confianza softmax media {p_ood[m].max(1).mean():.2f}")
        for p, d, pr in zip(ajenas, d_ood, p_ood):
            if d <= umbral:
                print(f"    aceptada: {p.parent.name}/{p.name} d={d:.3f} -> {clases[pr.argmax()]} {pr.max():.2f}")
        config["evaluacion_fotos_ajenas"] = {"fotos": len(ajenas), "rechazo_por_grupo": rechazo}

    (APP / "deteccion_ood.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Guardado: app/referencia_ood.npz, app/deteccion_ood.json y app/miniaturas/")


if __name__ == "__main__":
    main()
