"""Inferencia y detección de fotos ajenas al dataset, sin depender de Streamlit."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
CLASES_ESPERADAS = ["cazuela", "chacarero", "completo", "empanada", "humitas",
                    "mote_con_huesillo", "pastel_de_choclo", "sopaipilla"]
CONFIANZA_MINIMA = 0.60

# Rescate de fotos reales con poco parecido (p. ej. sopaipillas caseras o nortinas).
# Si la similitud queda bajo el umbral de rechazo pero las dos señales coinciden
# (el softmax está muy seguro y la foto de entrenamiento más parecida es del mismo plato),
# la foto pasa a "dudosa" en vez de "ajena". En validación rescata 6 de las 11 fotos
# reales que se rechazaban, todas bien clasificadas.
SIMILITUD_RESCATE = 0.60
CONFIANZA_RESCATE = 0.80


@dataclass
class Resultado:
    estado: str              # "segura", "dudosa" o "ajena"
    indice: int              # plato con mayor probabilidad
    confianza: float         # probabilidad softmax de ese plato
    probabilidades: np.ndarray
    similitud: float         # coseno con la foto de entrenamiento más parecida (0 a 1)
    vecino: str              # "clase/archivo.jpg" de esa foto
    clase_vecino: int
    rescatada: bool = False  # bajo el umbral de rechazo, pero salvada por la regla de rescate


class Clasificador:
    def __init__(self, base=BASE_DIR):
        base = Path(base)
        self.clases = json.loads((base / "class_names.json").read_text(encoding="utf-8"))
        self.contrato = json.loads((base / "model_contract.json").read_text(encoding="utf-8"))
        self.ood = json.loads((base / "deteccion_ood.json").read_text(encoding="utf-8"))
        if self.clases != CLASES_ESPERADAS or self.contrato["clases"] != self.clases:
            raise ValueError("El orden de las clases no coincide con el NB05.")
        if self.contrato["input_shape"] != [1, 224, 224, 3]:
            raise ValueError("El tamaño de entrada debe ser 224 × 224 RGB.")

        self.sesion = ort.InferenceSession(str(base / "modelo_cnn.onnx"),
                                           providers=["CPUExecutionProvider"])
        self.entrada = self.sesion.get_inputs()[0].name
        salidas = {o.name: o for o in self.sesion.get_outputs()}
        if not {"probabilidades", "caracteristicas"} <= set(salidas):
            raise ValueError("El ONNX no tiene la salida 'caracteristicas': "
                             "ejecuta scripts/preparar_deteccion_ood.py.")
        if salidas["probabilidades"].shape[-1] != len(self.clases):
            raise ValueError("La forma del modelo ONNX es incompatible con el contrato.")

        ref = np.load(base / "referencia_ood.npz")
        self.referencia = ref["caracteristicas"].astype(np.float32)
        self.etiquetas = ref["etiquetas"].astype(int)
        self.archivos = [str(a) for a in ref["archivos"]]
        self.sim_rechazo = 1.0 - self.ood["umbral_distancia"]
        self.sim_segura = 1.0 - self.ood["umbral_seguro"]

    @staticmethod
    def preparar(imagen):
        # Contrato del NB07: RGB -> 224 x 224 (bilineal) -> float32 de 0 a 255.
        # NO se divide entre 255: el modelo aplica preprocess_input de MobileNetV2 por dentro.
        imagen = ImageOps.exif_transpose(imagen).convert("RGB").resize((224, 224), Image.BILINEAR)
        return np.asarray(imagen, dtype=np.float32)[None, ...]

    def analizar(self, imagen):
        probs, feats = self.sesion.run(["probabilidades", "caracteristicas"],
                                       {self.entrada: self.preparar(imagen)})
        probs = probs[0]
        f = feats[0] / np.linalg.norm(feats[0])
        sims = self.referencia @ f
        j = int(np.argmax(sims))
        similitud = float(sims[j])
        indice = int(np.argmax(probs))
        confianza = float(probs[indice])

        clase_vecino = int(self.etiquetas[j])
        rescatable = (similitud >= SIMILITUD_RESCATE and confianza >= CONFIANZA_RESCATE
                      and clase_vecino == indice)

        if similitud < self.sim_rechazo and not rescatable:
            estado = "ajena"
        elif similitud < self.sim_segura or confianza < CONFIANZA_MINIMA:
            estado = "dudosa"
        else:
            estado = "segura"
        rescatada = similitud < self.sim_rechazo and rescatable
        return Resultado(estado, indice, confianza, probs, similitud,
                         self.archivos[j], clase_vecino, rescatada)
