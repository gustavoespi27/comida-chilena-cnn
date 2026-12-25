"""Entrena el clasificador de platos sobre SigLIP 2 y lo evalúa en fotos apartadas.

- Las fotos casi iguales (mismo plato con otro recorte) quedan siempre en el mismo grupo.
- 20 % de los grupos y 25 % de los temas ajenos se apartan como PRUEBA: no se usan para elegir nada.
- Hiperparámetros y umbrales salen de validación cruzada con el 80 % restante.
- Se entrena también con copias deterioradas (oscuras, movidas, giradas, chicas...) de cada foto.
- El clasificador tiene una clase extra, "ajena", entrenada con comidas y cosas que no son del menú.

Uso:
  python scripts/entrenar_motor.py             evalúa y guarda el modelo en app/
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.sparse.csgraph import connected_components
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from caracteristicas import RAIZ, de_rutas, fotos

APP = RAIZ / "app"
CASI_IGUAL = 0.93
C = 30  # elegido por validación cruzada entre 10, 30 y 100
# Temas que se parecen a un plato del menú hasta ser lo mismo: no son "ajenos" de verdad.
AMBIGUOS = {"flan", "kebab", "wm_ceviche"}


def cargar():
    datos = [d for d in fotos() if d[1] not in AMBIGUOS]
    f = de_rutas([d[0] for d in datos])
    nombre = np.array([d[1] for d in datos])
    tipo = np.array([d[2] for d in datos])
    clases = sorted(set(nombre[tipo == "plato"]))
    y = np.array([clases.index(n) if t == "plato" else len(clases) for n, t in zip(nombre, tipo)])
    # Grupos: casi duplicados para los platos, tema completo para lo ajeno.
    _, grupo = connected_components(f @ f.T > CASI_IGUAL, directed=False)
    grupo = grupo.astype(object)
    for i in np.where(tipo != "plato")[0]:
        grupo[i] = nombre[i]
    _, grupo = np.unique(grupo.astype(str), return_inverse=True)
    # Copias deterioradas (scripts/copias_deterioradas.py), en el mismo orden que las fotos.
    z = np.load(RAIZ / "dataset_ampliado" / "copias.npz")
    lugar = {c: i for i, c in enumerate(z["rutas"].tolist())}
    copias = np.zeros((len(datos), *z["f"].shape[1:]), np.float32)
    for i, d in enumerate(datos):
        j = lugar.get(d[0].relative_to(RAIZ).as_posix())
        if j is not None:
            copias[i] = z["f"][j]
    return [d[0] for d in datos], f, copias, y, nombre, tipo, grupo, clases


def separar(y, nombre, tipo, grupo, semilla=0):
    prueba = tipo == "wikimedia"
    platos = np.where(tipo == "plato")[0]
    _, b = next(StratifiedGroupKFold(5, shuffle=True, random_state=semilla).split(platos, y[platos], grupo[platos]))
    prueba[platos[b]] = True
    temas = np.unique(nombre[tipo == "ajena"])
    elegidos = np.random.default_rng(semilla).choice(temas, len(temas) // 4, replace=False)
    return prueba | np.isin(nombre, elegidos)


class Lineal:
    """La misma regresión logística de scikit-learn (class_weight="balanced"), resuelta en la GPU."""

    def fit(self, x, y, w, c):
        gpu = "cuda" if torch.cuda.is_available() else "cpu"
        n = int(y.max()) + 1
        w = w * (len(y) / (n * np.bincount(y, minlength=n)))[y]
        x, w = (torch.tensor(v, dtype=torch.float64, device=gpu) for v in (x, w))
        y = torch.tensor(y, device=gpu)
        a = torch.zeros(n, x.shape[1], dtype=torch.float64, device=gpu, requires_grad=True)
        b = torch.zeros(n, dtype=torch.float64, device=gpu, requires_grad=True)
        op = torch.optim.LBFGS([a, b], max_iter=2000, history_size=20, line_search_fn="strong_wolfe",
                               tolerance_grad=1e-7, tolerance_change=1e-10)
        total = w.sum()

        def paso():
            op.zero_grad()
            ce = torch.nn.functional.cross_entropy(x @ a.T + b, y, reduction="none")
            costo = ((w * ce).sum() + 0.5 / c * (a ** 2).sum()) / total
            costo.backward()
            return costo
        op.step(paso)
        self.coef_, self.intercept_ = a.detach().cpu().numpy(), b.detach().cpu().numpy()
        return self

    def predict_proba(self, x):
        return softmax(x @ self.coef_.T + self.intercept_, axis=1)


def entrenar(f, copias, y, c=None):
    """Regresión logística con la foto original (peso 1) y sus copias deterioradas (peso total 1)."""
    k = copias.shape[1]
    x = np.concatenate([f, copias.reshape(-1, f.shape[1])])
    yy = np.concatenate([y, np.repeat(y, k)])
    w = np.concatenate([np.ones(len(y)), np.full(len(y) * k, 1 / k)])
    return Lineal().fit(x, yy, w, c or C)


def fuera_de_pliegue(f, copias, y, grupo, c=None):
    """Probabilidades de cada foto (y de una copia deteriorada) con un modelo que no vio su grupo."""
    p, pc = np.zeros((len(y), y.max() + 1)), np.zeros((len(y), y.max() + 1))

    def pliegue(ab):
        a, b = ab
        m = entrenar(f[a], copias[a], y[a], c)
        p[b], pc[b] = m.predict_proba(f[b]), m.predict_proba(copias[b, 0])
    for ab in StratifiedGroupKFold(5, shuffle=True, random_state=1).split(f, y, grupo):
        pliegue(ab)
    return p, pc


def umbrales(p, y):
    """Se calculan fuera de pliegue: rechazar como máximo 2 % de platos reales, y que al responder
    "segura" se equivoque de plato en 1 % de las fotos como máximo."""
    n = p.shape[1] - 1
    plato, mal, conf = y < n, p[:, :n].argmax(1) != y, p[:, :n].max(1)
    u = {"ajena": float(np.quantile(p[plato, n], 0.98))}
    for t in np.arange(0.50, 0.96, 0.01):
        if ((conf >= t) & (p[:, n] < u["ajena"]) & mal)[plato].mean() <= 0.01:
            break
    u["segura"] = round(float(t), 2)
    return u


def decidir(p, u):
    """ajena si P(ajena) supera el umbral; segura si el plato supera el suyo; si no, dudosa."""
    n = p.shape[1] - 1
    return np.where(p[:, n] >= u["ajena"], "ajena", np.where(p[:, :n].max(1) >= u["segura"], "segura", "dudosa"))


def resumen(p, y, u):
    n = p.shape[1] - 1
    e, plato, bien = decidir(p, u), y < n, p[:, :n].argmax(1) == y
    ok3 = (np.argsort(-p[:, :n], 1)[:, :3] == y[:, None]).any(1)
    return {"platos": int(plato.sum()), "accuracy": bien[plato].mean(), "top3": ok3[plato].mean(),
            "f1_macro": f1_score(y[plato], p[plato, :n].argmax(1), average="macro"),
            "platos_segura": (e[plato] == "segura").mean(), "platos_dudosa": (e[plato] == "dudosa").mean(),
            "platos_rechazados": (e[plato] == "ajena").mean(),
            "segura_y_equivocada": ((e == "segura") & ~bien)[plato].mean(),
            "ajenas": int((~plato).sum()), "ajenas_rechazadas": (e[~plato] == "ajena").mean(),
            "ajenas_dudosa": (e[~plato] == "dudosa").mean(), "ajenas_segura": (e[~plato] == "segura").mean()}


def redondear(d):
    return {k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in d.items()}


def guardar(rutas, f, copias, y, tipo, grupo, clases, resultado):
    """Modelo final: mismos ajustes, entrenado con todas las fotos (también las de prueba)."""
    n = len(clases)
    p, _ = fuera_de_pliegue(f, copias, y, grupo)
    u = umbrales(p, y)
    m = entrenar(f, copias, y)
    pl = np.where(y < n)[0]
    archivos = [f"{rutas[i].parent.name}/{rutas[i].name}" for i in pl]
    np.savez_compressed(APP / "clasificador_platos.npz", pesos=m.coef_.astype(np.float32),
                        sesgo=m.intercept_.astype(np.float32), referencia=f[pl].astype(np.float16),
                        etiquetas=y[pl].astype(np.int16), archivos=np.array(archivos))
    # Solo se publican miniaturas del dataset original, que ya es público.
    for i, a in zip(pl, archivos):
        destino = APP / "miniaturas" / a
        if "dataset_comida_chilena" in rutas[i].parts and not destino.exists():
            imagen = Image.open(rutas[i]).convert("RGB")
            imagen.thumbnail((160, 160))
            imagen.save(destino, quality=75)
    info = {"motor": "SigLIP 2 base patch16-224 (Google, Apache 2.0), pesos a 8 bits",
            "fotos_platos": len(pl), "fotos_ajenas": int((y == n).sum()), "umbrales": u, "prueba": resultado}
    (APP / "class_names.json").write_text(json.dumps(clases, indent=2, ensure_ascii=False), encoding="utf-8")
    (APP / "evaluacion.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Guardado en app/. Umbrales finales:", u)


def main():
    rutas, f, copias, y, nombre, tipo, grupo, clases = cargar()
    n = len(clases)
    prueba = separar(y, nombre, tipo, grupo)
    d = ~prueba
    print(f"{n} platos, {int((y < n).sum())} fotos de platos, {int((y == n).sum())} ajenas; "
          f"prueba apartada: {int(prueba.sum())}")
    fd, yd, gd = f[d], y[d], grupo[d]
    p, pc = fuera_de_pliegue(fd, copias[d], yd, gd)
    u = umbrales(p, yd)
    print("umbrales", u)
    print("validación cruzada:", redondear(resumen(p, yd, u)))
    print("  con copias deterioradas:", redondear(resumen(pc, yd, u)))
    m = entrenar(fd, copias[d], yd)
    pp = m.predict_proba(f[prueba])
    r = redondear(resumen(pp, y[prueba], u))
    print("PRUEBA APARTADA:", r)
    np.savez(RAIZ / "dataset_ampliado" / "evaluacion.npz", p=pp, y=y[prueba], idx=np.where(prueba)[0],
             p_dev=p, y_dev=yd, idx_dev=np.where(d)[0], clases=np.array(clases))
    guardar(rutas, f, copias, y, tipo, grupo, clases, r)


if __name__ == "__main__":
    main()
