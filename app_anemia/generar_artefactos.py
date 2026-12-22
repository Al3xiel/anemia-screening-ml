"""Prepara los artefactos que usa la app a partir del modelo entrenado del proyecto.

Se ejecuta una sola vez desde la carpeta app_anemia/:  python generar_artefactos.py
Copia el modelo y las figuras, y calcula los valores de referencia
(promedios de entrenamiento, deciles de riesgo y métricas de prueba) que la app muestra.
"""
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score

RAIZ = Path(__file__).resolve().parent.parent
APP = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / 'src'))   # preprocessing.py: lo necesita el modelo guardado

shutil.copy(RAIZ / 'modelos' / 'modelo_regresion_logistica.joblib', APP / 'modelo_regresion_logistica.joblib')
for figura in ['03_curvas_roc_pr.png', '04_matrices_confusion.png', '08_mismo_presupuesto.png']:
    shutil.copy(RAIZ / 'figuras_modelado' / figura, APP / 'figuras' / figura)

modelo = joblib.load(APP / 'modelo_regresion_logistica.joblib')
pipeline, umbral = modelo['pipeline'], modelo['umbral']
preprocesamiento = pipeline.named_steps['preprocesamiento']

train = pd.read_csv(RAIZ / 'salidas' / 'train_limpio_Grupo1.csv')
test = pd.read_csv(RAIZ / 'salidas' / 'test_limpio_Grupo1.csv')
y_test = test.pop('Target_Anemia')
X_train = train.drop(columns=['id_hogar', 'id_nino', 'Target_Anemia'])
X_test = test.drop(columns=['id_hogar', 'id_nino'])

columnas = list(preprocesamiento.named_steps['transformacion'].get_feature_names_out())
T_train = pd.DataFrame(preprocesamiento.transform(X_train), columns=columnas)
prob_test = pipeline.predict_proba(X_test)[:, 1]
pred_test = (prob_test >= umbral).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred_test).ravel()

referencia = {
    'umbral': float(umbral),
    'columnas_transformadas': columnas,
    'promedio_entrenamiento': T_train.mean().round(6).to_dict(),
    'deciles_riesgo': np.quantile(prob_test, np.linspace(0.1, 0.9, 9)).round(4).tolist(),
    'prevalencia': round(float(y_test.mean()), 4),
    'metricas_test': {
        'Recall': round(tp / (tp + fn), 3),
        'Precisión': round(tp / (tp + fp), 3),
        'Especificidad': round(tn / (tn + fp), 3),
        'ROC-AUC': round(roc_auc_score(y_test, prob_test), 3),
        'PR-AUC': round(average_precision_score(y_test, prob_test), 3),
        '% de niños tamizados': round(100 * pred_test.mean(), 1),
    },
    'matriz_confusion': {'VP': int(tp), 'FN': int(fn), 'FP': int(fp), 'VN': int(tn)},
    'n_test': int(len(y_test)),
}
(APP / 'referencia.json').write_text(json.dumps(referencia, ensure_ascii=False, indent=2), encoding='utf-8')
print('Artefactos listos:', referencia['metricas_test'], referencia['matriz_confusion'])
