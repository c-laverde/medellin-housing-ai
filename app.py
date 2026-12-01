"""Medellín Housing Lab: inferencia únicamente, sin reentrenamiento.

La paleta de colores se define en .streamlit/config.toml (elige una de las
tres variantes incluidas). La app lee esos colores para sus tarjetas propias,
así que solo hay un lugar donde cambiar el tema.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Medellín Housing Lab', page_icon='🏠', layout='wide')

MODEL_PATH = Path(__file__).resolve().parent / 'modelo_regresion.joblib'
FEATURES = ['area_construida', 'estrato', 'habitaciones', 'banos', 'parqueaderos', 'antiguedad',
            'piso', 'ascensor', 'balcon', 'piscina', 'vigilancia', 'administracion', 'distancia_metro',
            'tipo_propiedad', 'sector', 'estado_propiedad']
SECTORES = ['Belén', 'El Poblado', 'Laureles-Estadio', 'Robledo', 'Buenos Aires', 'La América']
ESTADOS = ['Bueno', 'Nuevo', 'Por remodelar']


# ---------------------------------------------------------------- utilidades
def cop(valor: float) -> str:
    return '$' + f'{valor:,.0f}'.replace(',', '.') + ' COP'


def tema(opcion: str, defecto: str) -> str:
    """Lee un color del tema activo (config.toml) con un valor de respaldo."""
    try:
        return st.get_option(f'theme.{opcion}') or defecto
    except Exception:
        return defecto


@st.cache_resource
def cargar_modelo(ruta, modificacion):
    # Cargar únicamente un archivo de origen confiable, exportado por nosotros en Colab.
    return joblib.load(ruta)


def texto_sobre(color_hex: str) -> str:
    """Texto oscuro o blanco según la luminancia del fondo (contraste legible)."""
    h = color_hex.lstrip('#')
    try:
        r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except ValueError:
        return '#FFFFFF'
    canal = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    luminancia = 0.2126 * canal(r) + 0.7152 * canal(g) + 0.0722 * canal(b)
    return '#1A1206' if luminancia > 0.4 else '#FFFFFF'


TEMA_CARGADO = bool(st.get_option('theme.primaryColor'))
PRIMARIO = tema('primaryColor', '#0E7C66')
FONDO_2 = tema('secondaryBackgroundColor', '#E4EEE8')
TEXTO = tema('textColor', '#1D2B27')
SOBRE_PRIMARIO = texto_sobre(PRIMARIO)

st.markdown(f"""
<style>
  .block-container {{ padding-top: 2rem; max-width: 1180px; }}
  .hero {{ border-radius: 16px; padding: 1.4rem 1.6rem; margin-bottom: 1rem;
           background: {PRIMARIO}; color: {SOBRE_PRIMARIO}; }}
  .hero h1 {{ color: {SOBRE_PRIMARIO}; margin: 0; font-size: 1.9rem; padding: 0; }}
  .hero p  {{ margin: .35rem 0 0; opacity: .92; }}
  .paso {{ display: inline-flex; align-items: center; justify-content: center; width: 1.6rem;
           height: 1.6rem; border-radius: 50%; background: {PRIMARIO}; color: {SOBRE_PRIMARIO};
           font-weight: 700; font-size: .85rem; margin-right: .5rem; }}
  /* Botón principal legible también con la paleta oscura (acento ámbar). */
  button[kind="primary"], button[kind="primaryFormSubmit"] {{ color: {SOBRE_PRIMARIO} !important; }}
  .resultado {{ border-radius: 16px; padding: 1.2rem 1.4rem; background: {FONDO_2};
                border: 1px solid {PRIMARIO}; }}
  .resultado .etiqueta {{ font-size: .85rem; opacity: .75; color: {TEXTO}; }}
  .resultado .valor {{ font-size: 2.1rem; font-weight: 700; color: {PRIMARIO}; line-height: 1.2; }}
  .resultado .sub {{ font-size: 1.05rem; color: {TEXTO}; }}
</style>
""", unsafe_allow_html=True)


def titulo_paso(numero: int, texto: str) -> None:
    st.markdown(f'<h4><span class="paso">{numero}</span>{texto}</h4>', unsafe_allow_html=True)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown('### 🏠 Medellín Housing Lab')
    st.caption('Regresión lineal múltiple · Proyecto educativo de ciencia de datos')
    st.warning('Datos sintéticos. Las predicciones **no** son avalúos ni precios reales del mercado.', icon='⚠️')
    with st.expander('¿Cómo funciona?'):
        st.markdown(
            '1. Describe la ubicación y el tipo de vivienda.\n'
            '2. Completa sus características.\n'
            '3. Pulsa **Predecir precio**.\n\n'
            'Modelo: imputación + StandardScaler + OneHotEncoder + LinearRegression. '
            'No se entrena ni se necesita el CSV en esta aplicación.')
    if not TEMA_CARGADO:
        st.caption('ℹ️ No se encontró .streamlit/config.toml: se usan los colores por defecto de Streamlit.')

# ------------------------------------------------------------------- modelo
st.markdown('<div class="hero"><h1>Estima el precio de una vivienda en Medellín</h1>'
            '<p>Completa los dos pasos y obtén una estimación puntual del modelo entrenado en Colab.</p></div>',
            unsafe_allow_html=True)

if not MODEL_PATH.is_file():
    st.error('Falta **modelo_regresion.joblib**. Ejecuta la sección 15 del notebook en Colab, descarga el '
             'archivo y súbelo a la raíz del repositorio junto con app.py.', icon='📦')
    st.stop()
try:
    modelo = cargar_modelo(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    if list(modelo.feature_names_in_) != FEATURES:
        raise ValueError('Las columnas del modelo no coinciden con la aplicación.')
except Exception as exc:
    st.error('No se pudo cargar el modelo. Comprueba que fue exportado con el notebook y las versiones de '
             'requirements.txt.', icon='🚫')
    st.caption(str(exc))
    st.stop()

# ------------------------------------------- paso 1: fuera del formulario
# Estos campos cambian qué se pide en el paso 2, por eso actualizan la página al instante.
with st.container(border=True):
    titulo_paso(1, 'Tipo y ubicación')
    c1, c2, c3 = st.columns([1, 1.3, 1.3])
    with c1:
        tipo = st.radio('Tipo de propiedad', ['Apartamento', 'Casa'], horizontal=True,
                        help='Para casas no aplican piso, administración ni servicios comunes.')
    with c2:
        sector = st.selectbox('Sector', SECTORES)
    with c3:
        estado = st.selectbox('Estado de conservación', ESTADOS,
                              help='Una vivienda «Nueva» tiene como máximo un año de antigüedad.')
    estrato = st.select_slider('Estrato socioeconómico', options=list(range(1, 7)), value=5)

es_casa = tipo == 'Casa'
es_nueva = estado == 'Nuevo'

# ------------------------------------------------- paso 2: características
with st.form('vivienda', border=True):
    titulo_paso(2, 'Características de la vivienda')
    a, b, c = st.columns(3, gap='large')
    with a:
        st.markdown('**Espacios**')
        area = st.number_input('Área construida (m²)', 30.0, 320.0, 150.0, step=5.0)
        habitaciones = st.number_input('Habitaciones', 1, 6, 3)
        banos = st.number_input('Baños', 1, 5, 2)
        parqueaderos = st.number_input('Parqueaderos', 0, 3, 1)
    with b:
        st.markdown('**Edificio y entorno**')
        antiguedad = st.number_input('Antigüedad (años)', 0, 1 if es_nueva else 50, 0 if es_nueva else 10,
                                     help='Limitado a 0–1 años porque el estado es «Nuevo».' if es_nueva else None)
        piso = st.number_input('Piso', 0 if es_casa else 1, 18, 0 if es_casa else 4, disabled=es_casa,
                               help='No aplica para casas.' if es_casa else None)
        administracion = st.number_input('Administración mensual (COP)', 0, 2_000_000,
                                         0 if es_casa else 400_000, step=10_000, disabled=es_casa,
                                         help='No aplica para casas.' if es_casa else None)
        distancia = st.slider('Distancia al metro (km)', 0.1, 4.5, 1.2, step=0.1)
    with c:
        st.markdown('**Comodidades**')
        balcon = st.toggle('Balcón', value=True)
        ascensor = st.toggle('Ascensor', value=not es_casa, disabled=es_casa)
        piscina = st.toggle('Piscina', value=False, disabled=es_casa)
        vigilancia = st.toggle('Vigilancia', value=not es_casa, disabled=es_casa)
        if es_casa:
            st.caption('En casas, ascensor, piscina y vigilancia quedan desactivados, siguiendo el escenario simulado.')
    enviar = st.form_submit_button('Predecir precio', type='primary', use_container_width=True)

# ---------------------------------------------------------------- predicción
if enviar:
    if es_casa:  # garantía extra: valores fijos del escenario simulado
        piso, administracion, ascensor, piscina, vigilancia = 0, 0, False, False, False
    entrada = pd.DataFrame([{
        'area_construida': area, 'estrato': estrato, 'habitaciones': habitaciones, 'banos': banos,
        'parqueaderos': parqueaderos, 'antiguedad': antiguedad, 'piso': piso,
        'ascensor': int(ascensor), 'balcon': int(balcon), 'piscina': int(piscina),
        'vigilancia': int(vigilancia), 'administracion': administracion, 'distancia_metro': distancia,
        'tipo_propiedad': tipo, 'sector': sector, 'estado_propiedad': estado}], columns=FEATURES)
    try:
        precio = float(modelo.predict(entrada)[0])
    except Exception as exc:
        st.error(f'No fue posible generar una predicción: {exc}')
        st.stop()
    if not np.isfinite(precio) or precio <= 0:
        st.warning('El modelo produjo una estimación no válida. Revisa las características; '
                   'la regresión lineal no garantiza precios positivos.')
        st.stop()
    st.session_state['resultado'] = {'precio': precio, 'area': area, 'entrada': entrada,
                                     'paso1': (tipo, sector, estado, estrato),
                                     'resumen': f'{tipo} · {sector} · estrato {estrato} · {area:.0f} m²'}

resultado = st.session_state.get('resultado')
if resultado and resultado['paso1'] != (tipo, sector, estado, estrato):
    st.warning('Cambiaste el tipo, sector, estado o estrato después de la última predicción. '
               'Pulsa **Predecir precio** para actualizar la estimación.', icon='🔄')
    resultado = None
if resultado:
    st.markdown(f"""
    <div class="resultado">
      <div class="etiqueta">Precio estimado · {resultado['resumen']}</div>
      <div class="valor">{cop(resultado['precio'])}</div>
      <div class="sub">{cop(resultado['precio'] / resultado['area'])} por m²</div>
    </div>""", unsafe_allow_html=True)
    st.caption('Estimación puntual del pipeline entrenado en Colab; no incluye intervalo de incertidumbre. '
               'Si cambias los datos, vuelve a pulsar «Predecir precio».')
    with st.expander('Ver las variables enviadas al modelo'):
        st.dataframe(resultado['entrada'].T.rename(columns={0: 'Valor'}).astype(str), use_container_width=True)
else:
    st.info('Completa los pasos y pulsa **Predecir precio** para ver la estimación.', icon='👆')
