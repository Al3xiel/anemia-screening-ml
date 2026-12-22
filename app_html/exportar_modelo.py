"""Exporta el modelo de regresión logística y los resultados de prueba a datos_modelo.js.

La app HTML no necesita Python ni servidor: reproduce en JavaScript el mismo preprocesamiento
(agrupación de categorías, variables derivadas, imputación, escalado y one-hot) y la misma
regresión logística. Se ejecuta una sola vez desde la raíz del proyecto:

    python app_html/exportar_modelo.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

RAIZ = Path(__file__).resolve().parent.parent
CARPETA = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / 'src'))
import preprocessing  # noqa: E402, F401  (el pipeline guardado usa sus funciones)

# Los .joblib son artefactos propios del proyecto (no archivos de terceros), con su huella SHA-256 registrada.
modelo = joblib.load(RAIZ / 'modelos' / 'modelo_regresion_logistica.joblib')
pipeline, umbral = modelo['pipeline'], float(modelo['umbral'])
transformacion = pipeline.named_steps['preprocesamiento'].named_steps['transformacion']
regresion = pipeline.named_steps['modelo']

# ---------------------------------------------------------------- parámetros del preprocesamiento
bloques = []
for nombre, paso, columnas in transformacion.transformers_:
    if nombre == 'remainder':
        continue
    pasos = dict(paso.named_steps) if hasattr(paso, 'named_steps') else {'imputar': paso}
    imputar = pasos['imputar'].statistics_.tolist() if nombre != 'nominal' else None
    escalar = pasos.get('escalar')
    bloque = {'nombre': nombre, 'columnas': list(columnas), 'imputar': imputar}
    if nombre == 'potencia':
        bloque.update(lambdas=escalar.lambdas_.tolist(), media=escalar._scaler.mean_.tolist(),
                      escala=escalar._scaler.scale_.tolist())
    elif nombre == 'robusto':
        bloque.update(centro=escalar.center_.tolist(), escala=escalar.scale_.tolist())
    elif nombre == 'estandar':
        bloque.update(media=escalar.mean_.tolist(), escala=escalar.scale_.tolist())
    elif nombre == 'ordinal':
        bloque.update(minimo=escalar.data_min_.tolist(), rango=escalar.data_range_.tolist())
    elif nombre == 'nominal':
        bloque.update(categorias=[list(c) for c in paso.categories_],
                      omitida=[None if d is None else str(d) for d in paso.drop])
    bloques.append(bloque)

columnas_salida = list(transformacion.get_feature_names_out())

# ---------------------------------------------------------------- resultados en el conjunto de prueba
train = pd.read_csv(RAIZ / 'salidas' / 'train_limpio_Grupo1.csv')
test = pd.read_csv(RAIZ / 'salidas' / 'test_limpio_Grupo1.csv')
y_test = test['Target_Anemia'].to_numpy()
X_train = train.drop(columns=['id_hogar', 'id_nino', 'Target_Anemia'])
X_test = test.drop(columns=['id_hogar', 'id_nino', 'Target_Anemia'])

prob_rl = pipeline.predict_proba(X_test)[:, 1]
T_train = pd.DataFrame(pipeline.named_steps['preprocesamiento'].transform(X_train), columns=columnas_salida)

xgb = joblib.load(RAIZ / 'modelos' / 'modelo_xgboost.joblib')
xgb_pipe = xgb['pipeline'] if isinstance(xgb, dict) else xgb
prob_xgb = xgb_pipe.predict_proba(X_test)[:, 1]


def histograma(prob):
    """Conteo de niños con y sin anemia por intervalo de 0,001 del puntaje (exacto para umbrales de 3 decimales)."""
    caja = np.clip(np.floor(np.round(prob * 1000, 6)).astype(int), 0, 999)
    pos = np.bincount(caja[y_test == 1], minlength=1000)
    neg = np.bincount(caja[y_test == 0], minlength=1000)
    return {'pos': pos.tolist(), 'neg': neg.tolist()}


regla = (X_test['edad_meses_hijo'] < 24).to_numpy()
datos = {
    'umbral': umbral,
    'bloques': bloques,
    'columnas': columnas_salida,
    'coeficientes': regresion.coef_[0].round(8).tolist(),
    'intercepto': float(regresion.intercept_[0]),
    'promedio_entrenamiento': T_train.mean().round(8).tolist(),
    'deciles': np.quantile(prob_rl, np.linspace(0.1, 0.9, 9)).round(4).tolist(),
    'n_test': int(len(y_test)),
    'n_train': int(len(train)),
    'prevalencia': float(y_test.mean()),
    'auc': {'rl': {'roc': roc_auc_score(y_test, prob_rl), 'pr': average_precision_score(y_test, prob_rl)},
            'xgb': {'roc': roc_auc_score(y_test, prob_xgb), 'pr': average_precision_score(y_test, prob_xgb)}},
    'hist': {'rl': histograma(prob_rl), 'xgb': histograma(prob_xgb)},
    'regla_24m': {'vp': int((regla & (y_test == 1)).sum()), 'fp': int((regla & (y_test == 0)).sum())},
}
# La página solo lleva parámetros y conteos agregados, nunca registros de niños. Para comprobar que el
# JavaScript reproduce a scikit-learn, se puede pedir un archivo aparte con casos de prueba (no se publica).
if len(sys.argv) > 1:
    muestra = X_test.head(300)
    Path(sys.argv[1]).write_text(json.dumps({'x': muestra.astype(object).where(muestra.notna(), None).to_dict('records'),
                                             'p': prob_rl[:300].round(10).tolist()}), encoding='utf-8')
datos_js = ('// Generado por exportar_modelo.py: no editar a mano.\nconst MODELO = '
            + json.dumps(datos, ensure_ascii=False, separators=(',', ':')) + ';\n')

# index.html autocontenido: plantilla + datos + lógica del modelo, para abrirlo con doble clic sin servidor.
plantilla = (CARPETA / 'plantilla.html').read_text(encoding='utf-8-sig')
codigo = datos_js + '\n' + (CARPETA / 'modelo.js').read_text(encoding='utf-8')
(CARPETA / 'index.html').write_text(plantilla.replace('<!--DATOS_Y_MODELO-->', '<script>\n' + codigo + '</script>'),
                                    encoding='utf-8')
print('index.html listo', (CARPETA / 'index.html').stat().st_size // 1024, 'KB',
      {k: round(v['roc'], 3) for k, v in datos['auc'].items()})
