# Anemia Screening ML

Prioritizing childhood anemia screening in Peru with interpretable machine learning, using the 2024 national health survey (ENDES 2024).

> **Key result:** with the same number of blood tests, the model finds **555 children with anemia instead of 469** (+18 %) compared with testing every child under 24 months. Measured on 3,474 children from households not used for training.

## The problem

About 3 in 10 Peruvian children aged 6 to 59 months in the survey have anemia. Diagnosis needs a hemoglobin test, which can be a limited resource during home visits and in remote areas. This project asks:

*Can information that is already available before the blood test help decide which children to test first?*

The model ranks children by risk. It does not diagnose anemia or replace clinical judgment.

## Results

![Anemia cases detected with the same 1,182 tests](app_anemia/figuras/08_mismo_presupuesto.png)

*Anemia cases detected with the same 1,182 tests: "under 24 months" rule (grey), logistic regression (blue) and XGBoost (red). Figure labels are in Spanish.*

Performance on the held-out test set, with each model at its own decision threshold:

| Model | Recall | Precision | ROC-AUC | PR-AUC | Children tested |
|---|---:|---:|---:|---:|---:|
| **Logistic regression (selected)** | **0.615** | 0.442 | 0.679 | 0.486 | 43.8 % |
| XGBoost | 0.581 | 0.447 | 0.682 | 0.501 | 40.8 % |
| Rule: under 24 months | 0.430 | 0.397 | – | – | 34.0 % |

Logistic regression was selected because it was the only model to reach the recall target of 0.60, it is easier to explain, and the advantage of XGBoost in ROC-AUC and PR-AUC was not conclusive (household bootstrap, 95 % confidence intervals).

![Global importance of each variable](figuras_xai/02_importancia_shap_grupos.png)

*Share of the total SHAP contribution. Both models rely most on the child's age, the mother's hemoglobin, household wealth and altitude.*

## Approach

The project follows the six phases of CRISP-DM:

- **Data:** five ENDES 2024 files joined into one table with 17,369 children; 13,895 for training and 3,474 for testing.
- **Leakage control:** the child's own hemoglobin is excluded, and every learned transformation is fitted on training data only.
- **Validation:** cross-validation and the train/test split are grouped by household, so siblings never appear on both sides.
- **Threshold:** 0.51, chosen with out-of-fold predictions and never with the test set.
- **Explainability:** SHAP values, permutation importance and odds ratios. Individual explanations use fictional profiles.
- **Deployment:** a Streamlit app and a standalone HTML app that share the same preprocessing rules.

## Limitations

- **Moderate predictive power.** A ROC-AUC of 0.68 helps to rank children, not to rule anemia out: 420 of the 1,092 children with anemia in the test set are missed.
- **Urban–rural gap.** Recall is 77 % in rural areas but 52 % in urban areas. Separate thresholds narrow the gap but need further validation.
- **Uneven transfer between regions.** When a department is left out of training, its recall ranges from 0.36 to 0.76, with the lowest values on the urban coast.
- **Probabilities overestimate the real risk**, because the models were trained with class weights. They should be read as a ranking.
- **Missing factors.** The data used here do not include diet, iron supplementation or infections.

## Privacy

No survey records are published in this repository. The survey has no names, but combining altitude, age, sex and the mother's age makes 98.1 % of the records unique, so a child could be re-identified. The repository contains only code, trained models, aggregated results and fictional examples.

## Repository structure

```
├── notebooks/     full CRISP-DM notebook (in Spanish)
├── src/           preprocessing shared by training and the Streamlit app
├── app_anemia/    Streamlit app
├── app_html/      standalone HTML app, runs without a server
└── figuras_xai/   explainability figure used in this README
```

The notebook, the apps and the code comments are in Spanish.

## How to run

**HTML app:** download the repository and open `app_html/index.html` in a browser. Nothing needs to be installed, and the data entered never leaves the browser.

**Streamlit app:**

```bash
cd app_anemia
pip install -r requirements.txt
streamlit run app.py
```

**Notebook:** it was run with Python 3.14 and these versions:

```bash
pip install numpy==2.5.3 pandas==3.0.6 scipy==1.18.1 scikit-learn==1.9.1 xgboost==3.4.1 shap==0.54.1 matplotlib==3.11.2 seaborn==0.13.2 joblib==1.6.0 streamlit==1.67.0 ipykernel
```

Open `notebooks/anemia_screening_crispdm.ipynb` and run all cells. If the survey files are not in `Datasets_Anemia_ENDES/`, the notebook downloads them from the [INEI microdata portal](https://proyectos.inei.gob.pe/microdatos/). An optional comparison with the DHS Peru 2012 survey is skipped unless you add `PEKR6IFL.DTA`, which requires registration with [The DHS Program](https://dhsprogram.com).

## Author and context

**Gabriel Alexander Casas Sanchez** – Software Engineering student, Universidad Peruana de Ciencias Aplicadas (UPC), Lima, Peru. Research, modelling and development.

Originally submitted as a group assignment (Group 1) for the course *Metodología para Data Science* (1ACC0240), UPC, 2026. An AI assistant (Claude) helped adapt the code, the notebook texts and this README for publication.

**Data source:** Instituto Nacional de Estadística e Informática (INEI), *Encuesta Demográfica y de Salud Familiar – ENDES 2024*.
