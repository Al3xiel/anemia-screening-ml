# Priorización del tamizaje de anemia infantil (ENDES 2024)

Aplicación web en Streamlit que estima el riesgo de anemia de un niño de 6 a 59 meses con información disponible antes de la prueba de hemoglobina, indica si se debe priorizar su tamizaje y explica qué variables explican el resultado.

## Modelo

Regresión logística con ponderación de clases (C = 100) y umbral de decisión 0,51, dentro de un Pipeline de scikit-learn que incluye la agrupación de categorías, el feature engineering y las transformaciones (`../src/preprocessing.py`). Resultados en 3.474 niños de prueba: recall 0,615, precisión 0,442, ROC-AUC 0,679.

## Cómo ejecutar

```bash
python -m venv venv
venv\Scripts\Activate.ps1        # Windows (PowerShell)
pip install -r requirements.txt
python generar_artefactos.py      # solo si se reentrena el modelo; copia el modelo y calcula referencia.json
streamlit run app.py              # abre http://localhost:8501
```

## Estructura

```
app_anemia/
├── app.py                              # interfaz: formulario, predicción, explicación y desempeño
├── modelo_regresion_logistica.joblib   # pipeline entrenado + umbral
├── referencia.json                     # promedios de entrenamiento, deciles y métricas de prueba
├── generar_artefactos.py
├── figuras/                            # matrices de confusión, curvas ROC/PR, casos detectados
├── requirements.txt
└── README.md
```

## Despliegue en Streamlit Community Cloud

Entrar a share.streamlit.io, elegir este repositorio completo (la app usa `src/preprocessing.py`) y `app_anemia/app.py` como archivo principal. La app no guarda los datos ingresados.
