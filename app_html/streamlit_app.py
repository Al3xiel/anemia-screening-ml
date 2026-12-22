"""Publica la app HTML en Streamlit Community Cloud.

La página index.html ya contiene el modelo, por lo que Streamlit solo la muestra:
no se carga ningún .joblib ni se necesita scikit-learn en el servidor.
Ejecutar en local:  streamlit run streamlit_app.py
"""
from pathlib import Path

import streamlit as st

st.set_page_config(page_title='Riesgo de anemia infantil', page_icon='🩸', layout='wide')

# Quita los márgenes de Streamlit para que la app ocupe toda la ventana.
st.markdown("""
<style>
  .block-container { padding: 0 !important; max-width: 100% !important; }
  header[data-testid="stHeader"] { display: none; }
  iframe { display: block; }
</style>
""", unsafe_allow_html=True)

# index.html es un archivo propio del proyecto (generado por exportar_modelo.py), no contenido de usuarios.
# La altura se ajusta sola al contenido de la pestaña abierta.
st.iframe(Path(__file__).parent / 'index.html', height='content')
