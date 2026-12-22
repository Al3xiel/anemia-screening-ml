"""Deterministic preprocessing rules (no parameters are learned from the data).

Shared by the training notebook and the deployed app to avoid train-serving skew:
both apply exactly the same rules.

Author: Gabriel Alexander Casas Sanchez
"""
import numpy as np
import pandas as pd

# Agrupación de categorías nominales (diccionario ENDES + escalera JMP OMS/UNICEF).
GRUPOS = {
    'fuente_agua': {11: 'Red_publica', 12: 'Red_publica', 13: 'Red_publica',
                    21: 'Fuente_natural', 22: 'Fuente_natural', 41: 'Fuente_natural',
                    43: 'Fuente_natural', 51: 'Fuente_natural',
                    71: 'Embotellada', 61: 'Cisterna_otro', 96: 'Cisterna_otro'},
    'tipo_banio': {11: 'Red_publica', 12: 'Red_publica', 21: 'Mejorado_sin_red', 22: 'Mejorado_sin_red',
                   23: 'No_mejorado', 24: 'No_mejorado', 96: 'No_mejorado',
                   31: 'Sin_servicio', 32: 'Sin_servicio'},
    'material_piso': {11: 'Tierra', 21: 'Madera', 34: 'Cemento_ladrillo',
                      31: 'Acabado', 32: 'Acabado', 33: 'Acabado', 96: 'Otro_sin_dato'},
}


def agrupar_categorias(df):
    """Recodifica los códigos ENDES en grupos; un blanco o código no previsto pasa a 'Otro_sin_dato'."""
    df = df.copy()
    for columna, mapa in GRUPOS.items():
        df[columna] = df[columna].map(mapa).fillna('Otro_sin_dato')
    return df


def construir_features(df):
    """Feature Engineering con hipótesis de negocio explícitas (ver notebook, sección 3.5)."""
    df = df.copy()
    embarazada = df['madre_embarazada'].fillna(0).eq(1)
    umbral_oms = np.where(embarazada, 11.0, 12.0)
    df['anemia_madre'] = np.where(df['hemoglobina_madre'].isna(), np.nan,
                                  (df['hemoglobina_madre'] < umbral_oms).astype(float))
    df['proporcion_menores_5'] = df['menores_5_anios_hogar'] / df['cantidad_personas_hogar']
    df['menor_24_meses'] = (df['edad_meses_hijo'] < 24).astype(int)
    df['desnutricion_cronica'] = (df['z_score_talla_edad'] < -2).astype(int)
    df['area_rural'] = df['tipo_residencia'].eq(2).astype(int)
    df['sexo_mujer'] = df['sexo_hijo'].eq(2).astype(int)
    return df.drop(columns=['tipo_residencia', 'sexo_hijo', 'madre_embarazada'])
