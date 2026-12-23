# App HTML: priorización del tamizaje de anemia infantil

Página web autocontenida (`index.html`) que muestra:

- **Inputs del usuario:** datos del niño, de la madre y del hogar, con tres escenarios de ejemplo.
- **Predicción del modelo:** decisión (priorizar o no), puntaje de riesgo, decil frente a los niños de prueba y aporte de cada variable al resultado.
- **Gráficos explicativos:** matriz de confusión, curva ROC, curva Precisión-Recall, distribución del puntaje y casos detectados con el mismo número de pruebas, todos recalculados al mover el umbral de decisión y comparables entre regresión logística y XGBoost.

## Uso

Abrir `index.html` con doble clic en cualquier navegador. No necesita Python, servidor ni conexión a internet: el preprocesamiento y la regresión logística se calculan en JavaScript dentro del navegador, y los datos ingresados no se envían a ningún lado.

## Archivos

| Archivo | Contenido |
|---|---|
| `index.html` | App final, generada (no editar a mano) |
| `plantilla.html` | Interfaz: formulario, estilos y gráficos |
| `modelo.js` | Preprocesamiento, regresión logística, explicación y métricas en JavaScript |
| `exportar_modelo.py` | Lee el modelo entrenado y genera `index.html` con sus parámetros |

Para regenerar la app después de reentrenar el modelo, desde la raíz del proyecto:

```
python app_html/exportar_modelo.py
```

## Publicación en Streamlit Community Cloud

`streamlit_app.py` muestra `index.html` dentro de Streamlit, así que el servidor solo necesita `streamlit` (`requirements.txt`). Para probarlo en local: `streamlit run streamlit_app.py`.

1. Crear un repositorio público en GitHub y subir el contenido de esta carpeta: `streamlit_app.py`, `index.html`, `requirements.txt` y la carpeta `.streamlit`.
2. En share.streamlit.io, elegir Create app → Deploy a public app from GitHub, seleccionar el repositorio, la rama `main` y el archivo `streamlit_app.py`.
3. En Advanced settings elegir Python 3.12 y pulsar Deploy.

Cada vez que se regenere `index.html`, basta con subir el archivo nuevo al repositorio: Streamlit actualiza la app sola.

La página solo contiene los parámetros del modelo y conteos agregados del conjunto de prueba, nunca registros de niños. Sus predicciones coinciden con las de scikit-learn (diferencia máxima de 6 × 10⁻⁹ en 300 niños de prueba).
