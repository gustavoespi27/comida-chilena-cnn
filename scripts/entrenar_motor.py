"""Entrena el clasificador de platos sobre SigLIP 2 y lo evalúa en fotos apartadas.

- Las fotos casi iguales (mismo plato con otro recorte) quedan siempre en el mismo grupo.
- 20 % de los grupos y 25 % de los temas ajenos se apartan como PRUEBA: no se usan para elegir nada.
- Hiperparámetros y umbrales salen de validación cruzada con el 80 % restante.
- Se entrena también con copias deterioradas (oscuras, movidas, giradas, chicas...) de cada foto.
- El clasificador tiene una clase extra, "ajena", entrenada con comidas y cosas que no son del menú.

Uso:
  python scripts/entrenar_motor.py             evalúa y guarda el modelo en app/
"""
import csv
import json

import numpy as np
import torch
from PIL import Image
from scipy.sparse.csgraph import connected_components
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

from caracteristicas import RAIZ, de_rutas, fotos
from clasificador import FAMILIAS

APP = RAIZ / "app"
CASI_IGUAL = 0.93
C = 30  # elegido por validación cruzada entre 10, 30 y 100
# Temas que se parecen a un plato del menú hasta ser lo mismo: no son "ajenos" de verdad.
AMBIGUOS = {"flan", "kebab", "wm_ceviche", "grilled_cheese_sandwich"}
# Etiquetas: 0..n-1 platos, n "ajena", y desde n+1 una por familia (un completo de tipo indefinido).
# PERMITIDAS[y] son las respuestas correctas para cada etiqueta; la llena cargar().
PERMITIDAS = []


def paginas():
    """Página web de origen de cada foto: dos fotos de la misma página pueden ser del mismo plato."""
    salida = {}
    for f in (RAIZ / "dataset_ampliado").glob("*/*/fuentes.csv"):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            salida[f.parent / r["archivo"]] = r["pagina_origen"]
    for r in csv.DictReader(open(RAIZ / "fuentes_dataset_comida_chilena.csv", encoding="utf-8-sig")):
        salida[RAIZ / "dataset_comida_chilena" / r["clase"] / r["archivo"]] = r["pagina_origen"]
    return salida


def cargar():
    datos = [d for d in fotos() if d[1] not in AMBIGUOS]
    f = de_rutas([d[0] for d in datos])
    nombre = np.array([d[1] for d in datos], dtype="U40")
    tipo = np.array([d[2] for d in datos])
    clases = sorted(set(nombre[tipo == "plato"]))
    codigo = {c: i for i, c in enumerate(clases)} | {k: len(clases) + 1 + i for i, k in enumerate(FAMILIAS)}
    y = np.array([codigo[n] if t in ("plato", "familia") else len(clases) for n, t in zip(nombre, tipo)])
    PERMITIDAS[:] = [[i] for i in range(len(clases) + 1)] + [[clases.index(c) for c in v] for v in FAMILIAS.values()]
    # Grupos: casi duplicados o misma página web para los platos, tema completo para lo ajeno.
    origen = paginas()
    pagina = np.array([origen.get(d[0]) or str(d[0]) for d in datos])
    _, grupo = connected_components((f @ f.T > CASI_IGUAL) | (pagina[:, None] == pagina[None]), directed=False)
    for i in np.where(nombre == "sandwich_ajeno")[0]:  # sánguches extranjeros: 5 subtemas
        nombre[i] = f"sandwich_ajeno_{grupo[i] % 5}"
    grupo = grupo.astype(object)
    for i in np.where((tipo == "ajena") | (tipo == "wikimedia"))[0]:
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
    platos = np.where((tipo == "plato") | (tipo == "familia"))[0]
    _, b = next(StratifiedGroupKFold(5, shuffle=True, random_state=semilla).split(platos, y[platos], grupo[platos]))
    prueba[platos[b]] = True
    temas = np.unique(nombre[tipo == "ajena"])
    elegidos = np.random.default_rng(semilla).choice(temas, len(temas) // 4, replace=False)
    return prueba | np.isin(nombre, elegidos)


class Lineal:
    """La misma regresión logística de scikit-learn (class_weight="balanced"), resuelta en la GPU.

    Con una diferencia: una foto de una familia (y > n) solo pide que la suma de sus tipos sea alta.
    """

    def fit(self, x, y, w, c):
        gpu = "cuda" if torch.cuda.is_available() else "cpu"
        n = sum(len(p) == 1 for p in PERMITIDAS)
        exactas = np.bincount(y[y < n], minlength=n)
        peso = exactas.sum() / (n * exactas)
        peso = np.array([peso[p].min() for p in PERMITIDAS])
        fuera = np.ones((len(PERMITIDAS), n), bool)
        for i, p in enumerate(PERMITIDAS):
            fuera[i, p] = False
        w = w * peso[y]
        x, w = (torch.tensor(v, dtype=torch.float64, device=gpu) for v in (x, w))
        fuera = torch.tensor(fuera[y], device=gpu)
        a = torch.zeros(n, x.shape[1], dtype=torch.float64, device=gpu, requires_grad=True)
        b = torch.zeros(n, dtype=torch.float64, device=gpu, requires_grad=True)
        op = torch.optim.LBFGS([a, b], max_iter=2000, history_size=20, line_search_fn="strong_wolfe",
                               tolerance_grad=1e-7, tolerance_change=1e-10)
        total = w.sum()

        def paso():
            op.zero_grad()
            z = x @ a.T + b
            ce = z.logsumexp(1) - z.masked_fill(fuera, -torch.inf).logsumexp(1)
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
    n = sum(len(q) == 1 for q in PERMITIDAS)
    p, pc = np.zeros((len(y), n)), np.zeros((len(y), n))

    def pliegue(ab):
        a, b = ab
        m = entrenar(f[a], copias[a], y[a], c)
        p[b], pc[b] = m.predict_proba(f[b]), m.predict_proba(copias[b, 0])
    for ab in StratifiedGroupKFold(5, shuffle=True, random_state=1).split(f, y, grupo):
        pliegue(ab)
    return p, pc


def umbrales(p, y):
    """Se calculan fuera de pliegue: rechazar como máximo 2 % de platos reales, y que al responder
    "segura" se equivoque de plato en 1 % de las fotos como máximo. Los sánguches y completos, que
    se parecen más entre sí, tienen su propio umbral (2 % de error como máximo)."""
    n = p.shape[1] - 1
    plato, mal, conf = y < n, p[:, :n].argmax(1) != y, p[:, :n].max(1)
    tipos = np.isin(y, de_familia())
    u = {"ajena": float(np.quantile(p[y != n, n], 0.98))}
    for nombre, grupo, tope in (("segura", plato & ~tipos, 0.01), ("segura_tipo", tipos, 0.02)):
        for t in np.arange(0.50, 0.96, 0.01):
            if ((conf >= t) & (p[:, n] < u["ajena"]) & mal)[grupo].mean() <= tope:
                break
        u[nombre] = round(float(t), 2)
    return u


def de_familia():
    return sorted(i for p in PERMITIDAS if len(p) > 1 for i in p)


def decidir(p, u):
    """La misma regla que Clasificador.decidir en la app, para muchas fotos a la vez."""
    n = p.shape[1] - 1
    corte = np.where(np.isin(p[:, :n].argmax(1), de_familia()), u["segura_tipo"], u["segura"])
    return np.where(p[:, n] >= u["ajena"], "ajena", np.where(
        p[:, :n].max(1) >= corte, "segura", np.where(por_familia(p).max(1) >= u["segura"], "familia", "dudosa")))


def por_familia(p):
    return np.stack([p[:, q].sum(1) for q in PERMITIDAS if len(q) > 1], 1)


def resumen(p, y, u):
    n = p.shape[1] - 1
    e, plato, bien, ajena = decidir(p, u), y < n, p[:, :n].argmax(1) == y, y == n
    tipos = np.isin(y, de_familia())
    fam = [k for k, q in enumerate(q for q in PERMITIDAS if len(q) > 1) for _ in q]
    fam = dict(zip([i for q in PERMITIDAS if len(q) > 1 for i in q], fam))
    fam_bien = np.array([por_familia(p[i:i + 1]).argmax() == fam.get(y[i], y[i] - n - 1) for i in range(len(y))])
    ok3 = (np.argsort(-p[:, :n], 1)[:, :3] == y[:, None]).any(1)
    return {"platos": int(plato.sum()), "accuracy": bien[plato].mean(), "top3": ok3[plato].mean(),
            "f1_macro": f1_score(y[plato], p[plato, :n].argmax(1), average="macro"),
            "platos_segura": (e[plato] == "segura").mean(), "platos_familia": (e[plato] == "familia").mean(),
            "platos_dudosa": (e[plato] == "dudosa").mean(),
            "platos_rechazados": (e[plato] == "ajena").mean(),
            "segura_y_equivocada": ((e == "segura") & ~bien)[plato].mean(),
            "ajenas": int(ajena.sum()), "ajenas_rechazadas": (e[ajena] == "ajena").mean(),
            "ajenas_dudosa": np.isin(e[ajena], ["dudosa", "familia"]).mean(), "ajenas_segura": (e[ajena] == "segura").mean(),
            # Solo completos y sánguches: acertar el tipo exacto y acertar al menos la familia.
            "tipos": int(tipos.sum()), "tipos_accuracy": bien[tipos].mean(), "tipos_familia_correcta": fam_bien[tipos].mean(),
            "tipos_segura": (e[tipos] == "segura").mean(), "tipos_segura_y_equivocada": ((e == "segura") & ~bien)[tipos].mean(),
            "tipos_respuesta_familia": (e[tipos] == "familia").mean()}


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
    for i in de_familia():
        s = y[prueba] == i
        print(f"  {clases[i]:22} {int(s.sum()):3} fotos, acierta {(pp[s, :n].argmax(1) == i).mean():.0%}")
    np.savez(RAIZ / "dataset_ampliado" / "evaluacion.npz", p=pp, y=y[prueba], idx=np.where(prueba)[0],
             p_dev=p, y_dev=yd, idx_dev=np.where(d)[0], clases=np.array(clases))
    guardar(rutas, f, copias, y, tipo, grupo, clases, r)


if __name__ == "__main__":
    main()
