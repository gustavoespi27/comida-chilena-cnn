"""Compara el motor actual (MobileNetV2 del NB05) con SigLIP 2 y DINOv2 en los mismos datos.

MobileNetV2 usa su propia capa final. SigLIP 2 y DINOv2 quedan congelados: solo se entrena
encima una regresión logística, con la misma división 80/20 (semilla 42) del NB05.

Uso: python scripts/comparar_motores.py      (requiere torch, transformers y pruebas_ood/)
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorflow as tf
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold, cross_val_predict
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

RAIZ = Path(__file__).resolve().parent.parent
SIGLIP, DINO = "google/siglip2-base-patch16-224", "facebook/dinov2-base"
GRUPOS = ["no_comida", "otra_comida"]
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"
TEXTOS = {
    "cazuela": "cazuela, Chilean soup with meat, potato, pumpkin and corn on the cob",
    "chacarero": "chacarero, Chilean steak sandwich with green beans and tomato",
    "completo": "completo, Chilean hot dog with tomato, avocado and mayonnaise",
    "empanada": "empanada, baked or fried stuffed pastry",
    "humitas": "humitas, mashed corn wrapped in corn husks",
    "mote_con_huesillo": "mote con huesillo, Chilean drink with dried peaches and husked wheat",
    "pastel_de_choclo": "pastel de choclo, Chilean corn pie in a clay bowl",
    "sopaipilla": "sopaipilla, round flat fried pumpkin dough",
}


def abrir(ruta):
    return Image.open(ruta).convert("RGB")


def achicar(imagen, lado=768):
    # Solo acelera: SigLIP 2 y DINOv2 reciben 224 x 224 igual.
    copia = imagen.copy()
    copia.thumbnail((lado, lado), Image.BICUBIC, reducing_gap=3.0)
    return copia


def norma(f):
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def rasgos_mobilenet(imagenes):
    s = ort.InferenceSession(str(RAIZ / "app" / "modelo_cnn.onnx"), providers=["CPUExecutionProvider"])
    x = np.stack([np.asarray(i.resize((224, 224), Image.BILINEAR), dtype=np.float32) for i in imagenes])
    partes = [s.run(["caracteristicas", "probabilidades"], {"input": x[i:i + 32]}) for i in range(0, len(x), 32)]
    return norma(np.concatenate([p[0] for p in partes])), np.concatenate([p[1] for p in partes])


def rasgos_torch(nombre, imagenes):
    proc = AutoImageProcessor.from_pretrained(nombre)
    modelo = AutoModel.from_pretrained(nombre).to(DISPOSITIVO).eval()
    salida = []
    with torch.inference_mode():
        for i in range(0, len(imagenes), 32):
            px = proc(images=imagenes[i:i + 32], return_tensors="pt")["pixel_values"].to(DISPOSITIVO)
            r = (modelo.vision_model if hasattr(modelo, "vision_model") else modelo)(pixel_values=px)
            salida.append(r.pooler_output.float().cpu().numpy())
        textos = None
        if nombre == SIGLIP:
            tok = AutoTokenizer.from_pretrained(nombre)
            t = tok([f"This is a photo of {v}." for v in TEXTOS.values()], padding="max_length",
                    max_length=64, truncation=True, return_tensors="pt").to(DISPOSITIVO)
            textos = norma(modelo.text_model(input_ids=t["input_ids"]).pooler_output.float().cpu().numpy())
    vision = modelo.vision_model if hasattr(modelo, "vision_model") else modelo
    print(f"  parámetros de visión: {sum(p.numel() for p in vision.parameters()) / 1e6:.0f} M")
    return norma(np.concatenate(salida)), textos


def intervalo(ok):
    """Intervalo de Wilson al 95 %."""
    n, p, z = len(ok), np.mean(ok), 1.96
    c, m = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(float((c - m) / (1 + z * z / n)), 3), round(float((c + m) / (1 + z * z / n)), 3)]


def rechazo(val, ajenas):
    """Mayor = más raro. Umbral que acepta el 95 % de validación (igual para todos los motores)."""
    u = np.quantile(val, 0.95)
    return {g: {"rechazo": round(float(np.mean(a > u)), 3),
                "auc": round(float(roc_auc_score([0] * len(val) + [1] * len(a), np.r_[val, a])), 3)}
            for g, a in ajenas.items()}


def main():
    kw = dict(validation_split=0.20, seed=42, image_size=(224, 224), batch_size=64, shuffle=True)
    datos = str(RAIZ / "dataset_comida_chilena")
    ds = [tf.keras.utils.image_dataset_from_directory(datos, subset=s, **kw) for s in ("training", "validation")]
    clases = ds[0].class_names
    ajenas = {g: sorted((RAIZ / "pruebas_ood" / g).glob("*.jpg")) for g in GRUPOS}
    rutas = [Path(r) for d in ds for r in d.file_paths] + [r for g in GRUPOS for r in ajenas[g]]
    n_tr, n_val = len(ds[0].file_paths), len(ds[1].file_paths)
    y = np.array([clases.index(r.parent.name) for r in rutas[:n_tr + n_val]])
    tr, va = slice(0, n_tr), slice(n_tr, n_tr + n_val)
    corte = n_tr + n_val + len(ajenas["no_comida"])
    og = {"no_comida": slice(n_tr + n_val, corte), "otra_comida": slice(corte, None)}
    with ThreadPoolExecutor(8) as ex:
        imagenes = list(ex.map(abrir, rutas))
        chicas = list(ex.map(achicar, imagenes))
    print({"train": n_tr, "val": n_val} | {g: len(v) for g, v in ajenas.items()}, flush=True)

    res = {"imagenes": {"train": n_tr, "val": n_val} | {g: len(v) for g, v in ajenas.items()}}
    for motor in ("MobileNetV2 (actual)", "SigLIP 2", "DINOv2"):
        t0 = time.time()
        print(motor, flush=True)
        textos = None
        if motor.startswith("Mobile"):
            f, p = rasgos_mobilenet(imagenes)
            confianza = p.max(1)
        else:
            f, textos = rasgos_torch(SIGLIP if motor == "SigLIP 2" else DINO, chicas)
            busca = GridSearchCV(LogisticRegression(max_iter=2000), {"C": [1, 10, 100]},
                                 cv=StratifiedKFold(5, shuffle=True, random_state=42)).fit(f[tr], y[tr])
            p = busca.predict_proba(f)
            confianza = p.max(1)
        ok = p[va].argmax(1) == y[va]
        d = 1 - (f @ f[tr].T).max(1)
        r = {"accuracy_val": round(float(ok.mean()), 4), "errores_val": int((~ok).sum()),
             "ic95": intervalo(ok), "f1_macro": round(float(f1_score(y[va], p[va].argmax(1), average="macro")), 4),
             "rechazo_vecino": rechazo(d[va], {g: d[s] for g, s in og.items()}),
             "rechazo_confianza": rechazo(-confianza[va], {g: -confianza[s] for g, s in og.items()})}
        r["fallos"] = [f"{rutas[n_tr + i].name} -> {clases[p[va][i].argmax()]}" for i in np.where(~ok)[0]]
        u = np.quantile(d[va], 0.95)
        r["ajenas_aceptadas_por_vecino"] = [f"{rutas[i].name} -> {clases[p[i].argmax()]}"
                                            for i in range(n_tr + n_val, len(rutas)) if d[i] <= u]
        if textos is not None:
            r["accuracy_sin_entrenar"] = round(float(((f[va] @ textos.T).argmax(1) == y[va]).mean()), 4)
        if not motor.startswith("Mobile"):
            # Validación cruzada con todo el dataset; no aplica a MobileNetV2, que ya vio el 80 %.
            n = n_tr + n_val
            C = busca.best_params_["C"]
            cv = cross_val_predict(LogisticRegression(max_iter=2000, C=C), f[:n], y,
                                   cv=StratifiedKFold(5, shuffle=True, random_state=0))
            r["accuracy_cv5"] = round(float((cv == y).mean()), 4)
            # Clase extra "ajena": se entrena con unos temas y se prueba con temas distintos.
            fo = f[n:]
            tema = np.array([x.stem.rsplit("_", 1)[0] for x in rutas[n:]])
            grupo = np.array([x.parent.name for x in rutas[n:]])
            pred = np.zeros(len(fo), int)
            platos = []
            for a, b in GroupKFold(4).split(fo, groups=tema):
                m = LogisticRegression(max_iter=2000, C=C).fit(np.r_[f[tr], fo[a]], np.r_[y[tr], np.full(len(a), 8)])
                pred[b] = m.predict(fo[b])
                platos.append(m.predict(f[va]))
            platos = np.array(platos)
            r["con_clase_ajena"] = {g: round(float((pred[grupo == g] == 8).mean()), 3) for g in GRUPOS} | {
                "accuracy_platos": round(float((platos == y[va]).mean()), 4),
                "platos_rechazados": round(float((platos == 8).mean()), 4)}
        res[motor] = r
        print(json.dumps(r, ensure_ascii=False), f"{time.time() - t0:.0f}s", flush=True)
    (RAIZ / "scripts" / "comparacion_motores.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
