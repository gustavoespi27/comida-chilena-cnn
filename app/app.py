import base64
from html import escape
from io import BytesIO

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from clasificador import BASE_DIR, Clasificador
from platos import FAMILIAS, PLATOS

try:  # Fotos HEIC/HEIF de iPhone
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

# Cualquier formato que Pillow sepa abrir (JFIF es JPG con otra extensión).
FORMATOS = ["jpg", "jpeg", "jfif", "jpe", "pjpeg", "pjp", "png", "webp", "bmp",
            "gif", "tif", "tiff", "heic", "heif"]

st.set_page_config(page_title="Pebre · catador de comida chilena", page_icon="🌶️",
                   layout="wide", initial_sidebar_state="auto")

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,800&display=swap');
h1, h2, h3, .pebre-titulo { font-family: 'Fraunces', Georgia, serif !important; }
.pebre-hero { padding: 1.2rem 1.5rem; border-radius: 18px; margin-bottom: 1rem;
  background: linear-gradient(120deg, #C8102E 0%, #E0592A 55%, #F2B705 100%); color: #FFF8EC; }
.pebre-hero h1 { color: #FFF8EC !important; margin: 0; font-size: 2.4rem; }
.pebre-hero p { margin: .3rem 0 0; font-size: 1.05rem; opacity: .95; }
.veredicto { border-radius: 16px; padding: 1.1rem 1.3rem; margin-bottom: .8rem; }
.veredicto .grande { font-family: 'Fraunces', Georgia, serif; font-size: 2rem; font-weight: 800; line-height: 1.1; }
.veredicto .frase { font-size: 1.1rem; margin-top: .35rem; }
.v-segura { background: #E8F4E4; border-left: 8px solid #2E7D32; }
.v-dudosa, .v-familia { background: #FFF3D6; border-left: 8px solid #E0A200; }
.v-ajena  { background: #FDE5E5; border-left: 8px solid #C8102E; }
.barra { display: flex; align-items: center; gap: .6rem; margin: .25rem 0; }
.barra .nom { width: 9.5rem; font-size: .95rem; }
.barra .fondo { flex: 1; background: #F1E4CC; border-radius: 99px; height: 14px; overflow: hidden; }
.barra .relleno { height: 100%; border-radius: 99px; background: #C8102E; }
.barra .val { width: 3.6rem; text-align: right; font-variant-numeric: tabular-nums; }
.medidor { position: relative; height: 18px; border-radius: 99px; margin: .4rem 0 .2rem; }
.medidor .marca { position: absolute; top: -5px; width: 4px; height: 28px; background: #2B1B12; border-radius: 2px; }
.medidor-leyenda { display: flex; justify-content: space-between; gap: .4rem; font-size: .8rem; opacity: .75; }
.galeria { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: .7rem; margin-top: .5rem; }
.galeria figure { margin: 0; background: #F6E7CF; border-radius: 14px; overflow: hidden; }
.galeria img { width: 100%; aspect-ratio: 4 / 3; object-fit: cover; display: block; }
.galeria .sin-foto { aspect-ratio: 4 / 3; display: flex; align-items: center; justify-content: center; font-size: 3rem; }
.galeria figcaption { padding: .35rem .5rem; font-size: .9rem; font-weight: 600; }
[data-testid="stMain"] [data-testid="stImage"] img { max-height: 420px; object-fit: contain; }
/* Celular: todo en una columna, textos y márgenes más compactos */
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 4.2rem .8rem 3rem; }
  .pebre-hero { padding: .9rem 1rem; border-radius: 14px; }
  .pebre-hero h1 { font-size: 1.55rem; }
  .pebre-hero p { font-size: .92rem; }
  .veredicto { padding: .9rem 1rem; }
  .veredicto .grande { font-size: 1.55rem; }
  .veredicto .frase { font-size: 1rem; }
  .barra .nom { width: 7.6rem; font-size: .85rem; }
  .medidor-leyenda { font-size: .7rem; }
  .galeria { grid-template-columns: repeat(2, 1fr); gap: .5rem; }
  [data-testid="stMain"] [data-testid="stImage"] img { max-height: 240px; }
  /* El veredicto va antes que la foto: es lo primero que se quiere ver */
  .st-key-resultado [data-testid="stHorizontalBlock"] { flex-direction: column-reverse; }
}
</style>
""")


# Subir VERSION_MODELO cada vez que cambie clasificador.py: invalida la caché de Streamlit,
# que si no sigue usando el objeto creado con el código anterior.
VERSION_MODELO = 5


@st.cache_resource
def cargar_clasificador(version):
    return Clasificador()


try:
    modelo = cargar_clasificador(VERSION_MODELO)
except Exception as exc:
    st.error(f"No se pudo cargar el modelo o sus archivos: {exc}")
    st.stop()

clases = modelo.clases
CON_FOTO = [c for c in clases if (BASE_DIR / "ejemplos" / f"{c}.jpg").exists()]


def ficha(indice):
    return PLATOS[clases[indice]]


def leer(archivo):
    """Abre la foto subida; si está dañada, cortada o es gigante, avisa y devuelve None."""
    try:
        imagen = Image.open(archivo)
        imagen.load()
        return imagen
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, SyntaxError):
        st.error("No pude abrir esa imagen: puede estar dañada o incompleta. Prueba con otra foto.")
        return None


def miniatura(nombre):
    ruta = BASE_DIR / "miniaturas" / nombre
    return str(ruta) if ruta.exists() else None


@st.cache_data
def miniatura_base64(ruta, lado=320):
    imagen = Image.open(ruta).convert("RGB")
    imagen.thumbnail((lado, lado))
    buffer = BytesIO()
    imagen.save(buffer, format="JPEG", quality=80)
    return base64.b64encode(buffer.getvalue()).decode()


def galeria():
    # Los platos sin foto publicable muestran su emoji.
    def cabeza(c):
        if c in CON_FOTO:
            datos = miniatura_base64(str(BASE_DIR / "ejemplos" / f"{c}.jpg"))
            return f'<img alt="{escape(PLATOS[c]["nombre"])}" src="data:image/jpeg;base64,{datos}">'
        return f'<div class="sin-foto">{PLATOS[c]["emoji"]}</div>'

    orden = CON_FOTO + [c for c in clases if c not in CON_FOTO]
    tarjetas = "".join(f'<figure>{cabeza(c)}<figcaption>{PLATOS[c]["emoji"]} '
                       f'{escape(PLATOS[c]["nombre"])}</figcaption></figure>' for c in orden)
    st.html(f'<div class="galeria">{tarjetas}</div>')


def barras(probabilidades, cuantas=3):
    orden = probabilidades.argsort()[::-1][:cuantas]
    filas = "".join(
        f'<div class="barra"><span class="nom">{ficha(i)["emoji"]} {escape(ficha(i)["nombre"])}</span>'
        f'<span class="fondo"><span class="relleno" style="width:{probabilidades[i]*100:.1f}%;display:block"></span></span>'
        f'<span class="val">{probabilidades[i]:.0%}</span></div>'
        for i in orden)
    st.html(filas)


def medidor(r):
    # El límite se dibuja al centro; cada lado se estira por separado para que se lea bien.
    limite, corte, propia = 50, 1 - modelo.umbrales["ajena"], 1 - r.ajena
    valor = propia / corte * 50 if propia < corte else 50 + (propia - corte) / (1 - corte) * 50
    st.html(f"""
    <div class="medidor" style="background: linear-gradient(90deg,
        #F4B6B6 0%, #F4B6B6 {limite:.1f}%, #B9DFB0 {limite:.1f}%, #B9DFB0 100%);">
      <span class="marca" style="left: clamp(0px, calc({valor:.1f}% - 2px), calc(100% - 4px))"></span>
    </div>
    <div class="medidor-leyenda"><span>❌ no es de mi menú</span><span>✅ es de mi menú</span></div>
    """)


def veredicto(r):
    plato = ficha(r.indice)
    if r.estado == "ajena":
        titulo = "Esto no es de mi recetario"
        frase = (f"Esta foto no corresponde a mi dataset: no es ninguno de los {len(clases)} platos que conozco.")
    elif r.estado == "familia":
        familia = FAMILIAS[r.familia]
        titulo = f"{familia['emoji']} {escape(familia['titulo'])}"
        frase = (f"De eso estoy seguro, pero no del tipo. Me inclino por {escape(plato['nombre'].lower())}. "
                 f"{escape(familia['pista'])}")
    elif r.estado == "dudosa":
        titulo = f"¿{plato['emoji']} {escape(plato['nombre'])}?"
        frase = f"Diría que es {escape(plato['nombre'].lower())}, pero no estoy seguro. Tómalo con pinzas."
    else:
        titulo = f"{plato['emoji']} {escape(plato['nombre'])}"
        frase = escape(plato["frases"][int(r.similitud * 1e6) % len(plato["frases"])])
    st.html(f'<div class="veredicto v-{r.estado}"><div class="grande">{titulo}</div>'
            f'<div class="frase">{frase}</div></div>')


# ---------- Barra lateral: lo que el catador conoce ----------
with st.sidebar:
    st.markdown("### 🌶️ Hola, soy Pebre")
    fotos = f"{modelo.info['fotos_platos']:,}".replace(",", ".")
    st.write(f"Probé **{fotos} fotos** de comida chilena y aprendí a reconocer {len(clases)} platos. "
             "Si me muestras otra cosa, te lo voy a decir.")
    st.markdown(f"#### Los {len(clases)} platos que conozco")
    for clase in clases:
        p = PLATOS[clase]
        with st.expander(f"{p['emoji']} {p['nombre']}"):
            if clase in CON_FOTO:
                st.image(str(BASE_DIR / "ejemplos" / f"{clase}.jpg"), width="stretch")
            st.write(p["descripcion"])
            st.caption(f"Dato: {p['dato']}")
    st.markdown("#### Sobre el modelo")
    prueba = modelo.info["prueba"]
    st.caption(f"SigLIP 2 (Google, licencia Apache 2.0) con un clasificador propio. En "
               f"{prueba['platos']} fotos de prueba que no vio al entrenar acertó el plato en "
               f"{prueba['accuracy']:.1%}, y rechazó {prueba['ajenas_rechazadas']:.1%} de "
               f"{prueba['ajenas']} fotos ajenas. En los completos y sánguches acertó el tipo exacto en "
               f"{prueba['tipos_accuracy']:.0%} de {prueba['tipos']} fotos.")

# ---------- Encabezado ----------
st.html(f"""<div class="pebre-hero"><h1>🌶️ Pebre, catador de comida chilena</h1>
<p>Muéstrame un plato y te digo cuál es. Conozco {len(clases)}: desde la
cazuela y el completo hasta el curanto y las machas a la parmesana.</p></div>""")

origen = st.segmented_control("¿De dónde viene la foto?",
                              ["📁 Subir foto", "📷 Cámara", "🍽️ Un ejemplo"],
                              default="📁 Subir foto")
imagen = None
if origen == "📁 Subir foto":
    archivo = st.file_uploader("Foto del plato (JPG, PNG, JFIF, WEBP, HEIC…)", type=FORMATOS,
                               help="En el celular, este botón también deja sacar la foto con la cámara trasera.")
    if archivo is not None:
        imagen = leer(archivo)
elif origen == "📷 Cámara":
    foto = st.camera_input("Saca una foto al plato")
    if foto is not None:
        imagen = leer(foto)
elif origen == "🍽️ Un ejemplo":
    elegido = st.pills("Elige un plato", CON_FOTO, default=CON_FOTO[0],
                       format_func=lambda c: f"{PLATOS[c]['emoji']} {PLATOS[c]['nombre']}")
    if elegido:
        imagen = Image.open(BASE_DIR / "ejemplos" / f"{elegido}.jpg")

if imagen is None:
    st.info("Sube una foto, saca una con la cámara o elige un ejemplo para empezar.")
    st.markdown(f"#### Los {len(clases)} platos que conozco")
    galeria()
    st.stop()

resultado = modelo.analizar(imagen)

bloque = st.container(key="resultado")
col_foto, col_resultado = bloque.columns([1, 1.2], gap="large")
with col_foto:
    st.image(imagen, caption="Tu foto", width="stretch")

with col_resultado:
    veredicto(resultado)

    if resultado.estado != "ajena":
        st.markdown("**Lo que creo, en probabilidades**")
        barras(resultado.probabilidades)
        if resultado.estado == "familia":
            st.caption("Los tipos se parecen mucho: solo cambia el relleno, y en esta foto no lo veo claro.")
        elif resultado.estado == "dudosa":
            st.caption("Ningún plato me convence lo suficiente: estoy dividido.")
        p = ficha(resultado.indice)
        st.caption(f"**{p['nombre']}:** {p['descripcion']} {p['dato']}")

    st.markdown("**¿Es de mi menú?**")
    medidor(resultado)

EXPLICACION = (
    "1. **Miro:** SigLIP 2, una red que ya conoce millones de imágenes, resume la foto en 768 números.\n"
    f"2. **Decido:** un clasificador entrenado con mis fotos reparte el 100 % entre {len(clases)} platos y "
    "una opción más: *no es de mi menú*. Esa opción la aprendí viendo pizzas, hamburguesas, sushi, "
    "perros, calles y muchas otras cosas.\n\n"
    f"Si *no es de mi menú* llega al {modelo.umbrales['ajena']:.0%}, descarto la foto. Si no, y mi plato "
    f"favorito pasa el {modelo.umbrales['segura']:.0%}, respondo seguro; si no lo pasa, digo que dudo. "
    f"A los completos y sánguches, que se parecen entre sí, les pido {modelo.umbrales['segura_tipo']:.0%}. Si sé que "
    "es un completo pero no de qué tipo, digo justo eso.")

if resultado.estado == "ajena":
    # Sin pistas de plato: si no la conoce, no sugiere ninguno.
    with st.expander("🔎 ¿Por qué no la reconozco?"):
        st.markdown(EXPLICACION)
else:
    with st.expander("🔎 ¿Por qué lo creo?"):
        ruta = miniatura(resultado.vecino)
        c1, c2 = st.columns([1, 2]) if ruta else (None, st.container())
        if ruta:
            with c1:
                st.image(ruta, caption=f"Foto de entrenamiento más parecida "
                                       f"({PLATOS[clases[resultado.clase_vecino]]['nombre']})",
                         width="stretch")
        with c2:
            st.markdown(EXPLICACION)
            tabla = pd.DataFrame({"Plato": [PLATOS[c]["nombre"] for c in clases],
                                  "Probabilidad": resultado.probabilidades})
            st.dataframe(tabla.sort_values("Probabilidad", ascending=False), hide_index=True,
                         width="stretch",
                         column_config={"Probabilidad": st.column_config.ProgressColumn(
                             format="percent", min_value=0.0, max_value=1.0)})

st.caption("Pebre se equivoca: aprendió de fotos de internet, con buena luz y buen emplatado. "
           "Con otras comidas parecidas (un lomo saltado, una crème brûlée) a veces cree reconocer un "
           "plato chileno. Proyecto del curso Machine Learning 2026, INACAP.")
