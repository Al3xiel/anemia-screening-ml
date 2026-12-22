"""App de priorización del tamizaje de anemia infantil (ENDES 2024).

Autor: Gabriel Alexander Casas Sanchez. Presentado como trabajo grupal del curso (Grupo 1).

Ejecutar desde esta carpeta:  streamlit run app.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP.parent / 'src'))
import preprocessing  # noqa: E402, F401  (el pipeline guardado usa sus funciones)

st.set_page_config(page_title='Riesgo de anemia infantil', page_icon='🩸', layout='wide')

# Etiquetas legibles para los códigos ENDES que pide el formulario.
AGUA = {'Red pública dentro de la vivienda': 11, 'Red pública fuera de la vivienda': 12, 'Pilón o grifo público': 13,
        'Pozo en la vivienda': 21, 'Pozo público': 22, 'Manantial': 41, 'Río, acequia o laguna': 43,
        'Agua de lluvia': 51, 'Camión cisterna': 61, 'Agua embotellada': 71, 'Otra': 96}
BANIO = {'Red pública dentro de la vivienda': 11, 'Red pública fuera de la vivienda': 12,
         'Letrina ventilada': 21, 'Pozo séptico': 22, 'Letrina sin ventilación': 23, 'Pozo ciego o negro': 24,
         'Río, acequia o canal': 31, 'Sin servicio': 32, 'Otro': 96}
PISO = {'Tierra o arena': 11, 'Madera (entablados)': 21, 'Parquet o madera pulida': 31,
        'Láminas asfálticas, vinílicos o similares': 32, 'Losetas, terrazos o similares': 33,
        'Cemento o ladrillo': 34, 'Otro': 96}
EDUCACION = {'Sin educación': 0, 'Primaria': 1, 'Secundaria': 2, 'Superior': 3}
RIQUEZA = {'Quintil 1 (más pobre)': 1, 'Quintil 2': 2, 'Quintil 3': 3, 'Quintil 4': 4, 'Quintil 5 (más rico)': 5}

# Las columnas transformadas se suman a la variable de negocio de la que provienen.
GRUPOS = {
    'Edad del niño': ['edad_meses_hijo', 'menor_24_meses'],
    'Hemoglobina de la madre': ['hemoglobina_madre', 'anemia_madre'],
    'Índice de riqueza': ['indice_riqueza'],
    'Altitud': ['altitud_metros'],
    'Talla para la edad': ['z_score_talla_edad', 'desnutricion_cronica'],
    'Peso para la talla': ['z_score_peso_talla'],
    'Educación de la madre': ['nivel_educativo_madre'],
    'Edad de la madre': ['edad_madre'],
    'Composición del hogar': ['cantidad_personas_hogar', 'menores_5_anios_hogar', 'proporcion_menores_5'],
    'Sexo del niño': ['sexo_mujer'],
    'Área de residencia': ['area_rural'],
    'Fuente de agua': ['fuente_agua_'],
    'Tipo de baño': ['tipo_banio_'],
    'Material del piso': ['material_piso_'],
}


@st.cache_resource
def cargar_modelo():
    # El .joblib es un artefacto propio del proyecto (generado por generar_artefactos.py); no se cargan
    # archivos subidos por usuarios. En producción se verifica su huella SHA-256 antes de cargarlo.
    modelo = joblib.load(APP / 'modelo_regresion_logistica.joblib')
    referencia = json.loads((APP / 'referencia.json').read_text(encoding='utf-8'))
    return modelo['pipeline'], modelo['umbral'], referencia


pipeline, UMBRAL, REF = cargar_modelo()
PREPROCESAMIENTO = pipeline.named_steps['preprocesamiento']
COEFICIENTES = pd.Series(pipeline.named_steps['modelo'].coef_[0], index=REF['columnas_transformadas'])
PROMEDIO = pd.Series(REF['promedio_entrenamiento'])


def contribuciones(nino):
    """Aporte de cada variable de negocio al riesgo: coeficiente × (valor del niño − promedio de entrenamiento).

    En una regresión logística esto equivale a los valores SHAP con variables independientes.
    """
    transformado = pd.Series(np.asarray(PREPROCESAMIENTO.transform(nino), dtype=float)[0],
                             index=REF['columnas_transformadas'])
    aporte = COEFICIENTES * (transformado - PROMEDIO)
    por_grupo = {}
    for grupo, prefijos in GRUPOS.items():
        columnas = [c for c in aporte.index if any(c == p or (p.endswith('_') and c.startswith(p)) for p in prefijos)]
        por_grupo[grupo] = aporte[columnas].sum()
    return pd.Series(por_grupo).sort_values(key=abs, ascending=False)


def decil_de_riesgo(probabilidad):
    return int(np.searchsorted(REF['deciles_riesgo'], probabilidad, side='right')) + 1


# ------------------------------------------------------------------ interfaz
st.title('Priorización del tamizaje de anemia infantil')
st.caption('Niños de 6 a 59 meses · Modelo de regresión logística entrenado con la ENDES 2024 (INEI) · '
           'Autor: Gabriel Alexander Casas Sanchez · Metodología para Data Science (1ACC0240), UPC')

pestana_prediccion, pestana_desempeno, pestana_modelo = st.tabs(
    ['Predicción', 'Desempeño del modelo', 'Acerca del modelo'])

with st.sidebar:
    st.header('Datos del niño y su hogar')
    st.caption('Información disponible antes de la prueba de hemoglobina del niño.')
    escenario = st.radio('Escenario de ejemplo', ['Personalizado', 'Niño pequeño en la sierra rural',
                                                   'Niña mayor en la costa urbana'])
    base = {'Personalizado': dict(edad=18, sexo='Hombre', altitud=1200, area='Urbana', riqueza='Quintil 2',
                                  hb=12.4, educacion='Secundaria', edad_madre=29, agua='Red pública dentro de la vivienda',
                                  banio='Red pública dentro de la vivienda', piso='Cemento o ladrillo'),
            'Niño pequeño en la sierra rural': dict(edad=14, sexo='Hombre', altitud=3800, area='Rural',
                                                    riqueza='Quintil 1 (más pobre)', hb=11.2, educacion='Primaria',
                                                    edad_madre=24, agua='Manantial', banio='Sin servicio',
                                                    piso='Tierra o arena'),
            'Niña mayor en la costa urbana': dict(edad=52, sexo='Mujer', altitud=80, area='Urbana',
                                                  riqueza='Quintil 4', hb=13.1, educacion='Superior', edad_madre=33,
                                                  agua='Red pública dentro de la vivienda',
                                                  banio='Red pública dentro de la vivienda',
                                                  piso='Losetas, terrazos o similares')}[escenario]

    st.subheader('Niño')
    edad = st.slider('Edad (meses)', 6, 59, base['edad'])
    sexo = st.radio('Sexo', ['Hombre', 'Mujer'], index=['Hombre', 'Mujer'].index(base['sexo']), horizontal=True)
    z_talla = st.number_input('Talla para la edad (z-score)', -6.0, 6.0, -0.9, 0.1)
    z_peso_talla = st.number_input('Peso para la talla (z-score)', -6.0, 6.0, 0.5, 0.1)

    st.subheader('Madre')
    hb_madre = st.number_input('Hemoglobina de la madre (g/dL)', 4.0, 19.0, base['hb'], 0.1)
    embarazada = st.checkbox('La madre está gestando')
    edad_madre = st.slider('Edad de la madre (años)', 14, 49, base['edad_madre'])
    educacion = st.selectbox('Nivel educativo de la madre', list(EDUCACION), index=list(EDUCACION).index(base['educacion']))

    st.subheader('Hogar y vivienda')
    area = st.radio('Área de residencia', ['Urbana', 'Rural'], index=['Urbana', 'Rural'].index(base['area']), horizontal=True)
    altitud = st.number_input('Altitud (m s. n. m.)', 0, 5100, base['altitud'], 50)
    riqueza = st.selectbox('Índice de riqueza', list(RIQUEZA), index=list(RIQUEZA).index(base['riqueza']))
    personas = st.slider('Personas en el hogar', 2, 19, 5)
    menores_5 = st.slider('Menores de 5 años en el hogar', 1, 5, 1)
    agua = st.selectbox('Fuente de agua', list(AGUA), index=list(AGUA).index(base['agua']))
    banio = st.selectbox('Tipo de baño', list(BANIO), index=list(BANIO).index(base['banio']))
    piso = st.selectbox('Material del piso', list(PISO), index=list(PISO).index(base['piso']))

nino = pd.DataFrame([{
    'edad_meses_hijo': edad, 'sexo_hijo': 2 if sexo == 'Mujer' else 1,
    'z_score_talla_edad': z_talla, 'z_score_peso_edad': 0.0, 'z_score_peso_talla': z_peso_talla,
    'hemoglobina_madre': hb_madre, 'madre_embarazada': float(embarazada), 'edad_madre': edad_madre,
    'nivel_educativo_madre': float(EDUCACION[educacion]), 'tipo_residencia': 2 if area == 'Rural' else 1,
    'cantidad_personas_hogar': max(personas, menores_5 + 1), 'menores_5_anios_hogar': menores_5,
    'altitud_metros': altitud, 'fuente_agua': AGUA[agua], 'tipo_banio': BANIO[banio],
    'material_piso': float(PISO[piso]), 'indice_riqueza': RIQUEZA[riqueza],
}])

probabilidad = float(pipeline.predict_proba(nino)[0, 1])
tamizar = probabilidad >= UMBRAL
decil = decil_de_riesgo(probabilidad)
aportes = contribuciones(nino)

with pestana_prediccion:
    c1, c2, c3 = st.columns(3)
    c1.metric('Decisión del modelo', 'Priorizar tamizaje' if tamizar else 'No priorizar')
    c2.metric('Puntaje de riesgo', f'{probabilidad:.2f}', f'umbral {UMBRAL:.2f}', delta_color='off')
    c3.metric('Posición frente a otros niños', f'Decil {decil} de 10', '10 = mayor riesgo', delta_color='off')

    if tamizar:
        st.error('Riesgo alto: se recomienda priorizar la prueba de hemoglobina de este niño.')
    else:
        st.success('Riesgo por debajo del umbral: el niño no se prioriza, pero no se descarta. '
                   'Si presenta signos clínicos de anemia debe evaluarse igual.')
    st.caption('El puntaje sirve para ordenar a los niños por prioridad. No es la probabilidad clínica de anemia: '
               'el modelo se entrenó con ponderación de clases y sobrestima el riesgo real.')

    st.subheader('¿Por qué el modelo da este resultado?')
    principales = aportes.head(8)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(principales.index, principales.values,
            color=['#c0392b' if v > 0 else '#1f6fb2' for v in principales.values])
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('Aporte al riesgo (log-odds). Rojo: aumenta el riesgo; azul: lo reduce')
    ax.spines[['top', 'right']].set_visible(False)
    st.pyplot(fig, width='stretch')

    razones = [g for g, v in aportes.items() if v > 0][:3]
    if razones:
        st.write('Principales razones que aumentan el riesgo: ' + ', '.join(r.lower() for r in razones) + '.')

with pestana_desempeno:
    st.subheader(f'Resultados en {REF["n_test"]:,} niños de prueba (hogares no usados en el entrenamiento)'.replace(',', '.'))
    st.dataframe(pd.DataFrame({'Valor': REF['metricas_test']}), width='content')
    m = REF['matriz_confusion']
    st.write(f'De {m["VP"] + m["FN"]:,} niños con anemia, el modelo prioriza a {m["VP"]:,} y deja sin priorizar a '
             f'{m["FN"]:,}. Con el mismo número de pruebas que la regla "menor de 24 meses", detecta 86 casos más.'
             .replace(',', '.'))
    st.image(str(APP / 'figuras' / '04_matrices_confusion.png'), caption='Matrices de confusión en el conjunto de prueba')
    st.image(str(APP / 'figuras' / '03_curvas_roc_pr.png'), caption='Curvas ROC y Precisión-Recall')
    st.image(str(APP / 'figuras' / '08_mismo_presupuesto.png'), caption='Casos detectados con el mismo presupuesto de pruebas')

with pestana_modelo:
    st.markdown(
        '- Modelo: regresión logística con ponderación de clases (C = 100) y umbral de decisión 0,51, '
        'elegido para detectar al menos el 60 % de los casos.\n'
        '- Datos: ENDES 2024, 17.369 niños de 6 a 59 meses; validación cruzada agrupada por hogar.\n'
        '- Variables: edad, sexo y antropometría del niño; hemoglobina, edad y educación de la madre; '
        'área, altitud, riqueza, composición del hogar, agua, saneamiento y piso.\n'
        '- La explicación de cada predicción suma los aportes de cada variable sobre el promedio de entrenamiento.\n'
        '- Uso previsto: ordenar a quién se le hace primero la prueba de hemoglobina. No reemplaza el diagnóstico.\n'
        '- Privacidad: la app no guarda los datos ingresados ni usa identificadores personales.')
