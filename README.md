<!-- Badges -->
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Microsoft-9ACD32)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Ensemble-F7931E?logo=scikit-learn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)
![Healthcare AI](https://img.shields.io/badge/Healthcare-AI-red?logo=heart&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

# Personalized Medication AI - Warfarin Dosing Prediction

End-to-end **personalized warfarin dosing prediction** system using the **IWPC (International Warfarin Pharmacogenomics Consortium)** pharmacogenomics dataset. The model classifies patients into therapeutic dose categories based on **genetic variants** (CYP2C9, VKORC1) and **clinical features**, supporting precision medicine initiatives.

> **Responsible AI Notice**: This project is for research and educational purposes only. It is NOT intended for clinical decision-making without proper validation, regulatory approval, and physician oversight.

## Architecture

```
┌───────────────────────────────────────────────────────┐
│              IWPC PHARMACOGENOMICS DATASET              │
│  (Genetics: CYP2C9, VKORC1 | Clinical: age, weight,   │
│   height, medications, comorbidities)                   │
└────────────────────────┬──────────────────────────────┘
                         │
         ┌───────────────▼────────────────┐
         │       FEATURE ENGINEERING       │
         │  ┌──────────────────────────┐   │
         │  │ BMI calculation          │   │
         │  │ Drug interaction flags   │   │
         │  │ Polypharmacy score       │   │
         │  │ Genetic variant encoding │   │
         │  └──────────────────────────┘   │
         └───────────────┬────────────────┘
                         │
         ┌───────────────▼────────────────┐
         │   PREPROCESSING PIPELINE        │
         │   (No data leakage)             │
         │  ┌──────────────────────────┐   │
         │  │ MICE Imputation (in-pipe)│   │
         │  │ SMOTE Balancing          │   │
         │  │ Feature Scaling          │   │
         │  └──────────────────────────┘   │
         └───────────────┬────────────────┘
                         │
         ┌───────────────▼────────────────┐
         │       OPTUNA BAYESIAN HPO       │
         └───────────────┬────────────────┘
                         │
    ┌────────────┬───────┴────────┬────────────┐
    ▼            ▼                ▼             ▼
┌────────┐ ┌──────────┐  ┌───────────┐ ┌────────────┐
│LightGBM│ │ XGBoost  │  │  Random   │ │  Voting    │
│        │ │          │  │  Forest   │ │  Classifier│
└───┬────┘ └────┬─────┘  └─────┬─────┘ └─────┬──────┘
    │           │              │              │
    └───────────┴──────┬───────┴──────────────┘
                       │
          ┌────────────▼─────────────┐
          │  STACKING CLASSIFIER      │
          │  (LR meta-learner)        │
          └────────────┬─────────────┘
                       │
          ┌────────────▼─────────────┐
          │  SHAP EXPLAINABILITY      │
          │  (Feature importance,     │
          │   patient-level explain.) │
          └──────────────────────────┘
```

## Key Features

- **Pharmacogenomics-Driven** -- leverages CYP2C9 and VKORC1 genetic variants as primary predictors for warfarin sensitivity
- **Feature Engineering** -- BMI calculation, drug interaction flags, polypharmacy scoring from medication lists
- **MICE Imputation in Pipeline** -- multiple imputation by chained equations integrated into the sklearn pipeline to prevent data leakage between train/test splits
- **SMOTE Balancing** -- synthetic minority over-sampling to address class imbalance in dose categories
- **Multi-Model Ensemble** -- LightGBM, XGBoost, Random Forest combined via VotingClassifier and StackingClassifier with Logistic Regression meta-learner
- **Optuna HPO** -- Bayesian hyperparameter optimization for each base model
- **SHAP Explainability** -- global and patient-level feature importance for clinical interpretability
- **HIPAA/GDPR Considerations** -- anonymization pipeline and data handling practices aligned with healthcare privacy regulations
- **Agile Development** -- sprint-based development with structured changelog tracking

## Clinical Relevance

Warfarin is a widely prescribed anticoagulant with a **narrow therapeutic index**. Incorrect dosing can lead to:
- **Under-dosing**: risk of thromboembolism (blood clots)
- **Over-dosing**: risk of hemorrhage (bleeding)

Genetic variants in **CYP2C9** (metabolizer enzyme) and **VKORC1** (drug target) account for a significant portion of inter-patient dose variability. This model aims to assist in predicting appropriate dose categories to support pharmacogenomics-guided dosing decisions.

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare data

Obtain the IWPC dataset and place it in the `data/` directory:

```
data/
├── iwpc_warfarin.csv
└── processed/
```

### 3. Feature engineering and preprocessing

```bash
python preprocess.py --input data/iwpc_warfarin.csv --output data/processed/
```

### 4. Hyperparameter optimization

```bash
python optimize.py --n-trials 100 --model lightgbm
```

### 5. Train

```bash
python train.py --config configs/stacking.yaml
```

### 6. Evaluate and explain

```bash
python evaluate.py --model checkpoints/stacking_model.pkl
python explain.py --model checkpoints/stacking_model.pkl --patient-id 42
```

## Results

| Model | Accuracy (CV) | F1 Macro (CV) | Notes |
|-------|---------------|----------------|-------|
| LightGBM | _TBD_ | _TBD_ | Tuned with Optuna |
| XGBoost | _TBD_ | _TBD_ | Tuned with Optuna |
| Random Forest | _TBD_ | _TBD_ | Tuned with Optuna |
| VotingClassifier | _TBD_ | _TBD_ | Soft voting ensemble |
| StackingClassifier | _TBD_ | _TBD_ | LR meta-learner |

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Gradient Boosting | LightGBM, XGBoost |
| Ensemble | VotingClassifier, StackingClassifier (scikit-learn) |
| Balancing | SMOTE (imbalanced-learn) |
| HPO | Optuna |
| Explainability | SHAP |
| Imputation | MICE (scikit-learn IterativeImputer) |
| Visualization | matplotlib, seaborn |

## Responsible AI & Privacy

- Patient data is **never committed** to version control
- Feature engineering pipeline includes **anonymization** steps
- Model explanations via SHAP support **clinical transparency**
- Development follows **HIPAA/GDPR** awareness principles for data handling
- This tool is **not a substitute** for clinical judgment -- always consult a qualified healthcare professional

## Project Structure

```
personalized-medication-ai/
├── configs/              # Model and training configurations
├── data/                 # Patient data (not tracked)
├── notebooks/            # EDA and analysis notebooks
├── src/                  # Source code
│   ├── features.py       # Feature engineering
│   ├── imputation.py     # MICE imputation pipeline
│   ├── models.py         # Model definitions
│   ├── balancing.py      # SMOTE and class balancing
│   └── utils.py          # Utility functions
├── preprocess.py         # Preprocessing entry point
├── optimize.py           # Optuna HPO script
├── train.py              # Training script
├── evaluate.py           # Evaluation script
├── explain.py            # SHAP analysis script
├── CHANGELOG.md          # Sprint-based changelog
├── requirements.txt
└── README.md
```

---

# IA de Medicacion Personalizada - Prediccion de Dosis de Warfarina (ES)

Sistema integral de **prediccion personalizada de dosis de warfarina** utilizando el dataset farmacogenomico **IWPC (International Warfarin Pharmacogenomics Consortium)**. El modelo clasifica pacientes en categorias de dosis terapeutica basandose en **variantes geneticas** (CYP2C9, VKORC1) y **caracteristicas clinicas**, apoyando iniciativas de medicina de precision.

> **Aviso de IA Responsable**: Este proyecto es solo para fines de investigacion y educacion. NO esta destinado a la toma de decisiones clinicas sin la validacion adecuada, aprobacion regulatoria y supervision medica.

## Descripcion

Este proyecto construye un pipeline de prediccion de extremo a extremo para la dosificacion personalizada de warfarina. La warfarina es un anticoagulante ampliamente prescrito con un **indice terapeutico estrecho** -- una dosis incorrecta puede provocar tromboembolismo (subdosificacion) o hemorragia (sobredosificacion). Las variantes geneticas en CYP2C9 y VKORC1 explican una porcion significativa de la variabilidad inter-paciente en la dosis requerida.

## Caracteristicas Principales

- **Basado en Farmacogenomica** -- utiliza variantes geneticas CYP2C9 y VKORC1 como predictores principales
- **Ingenieria de Features** -- calculo de IMC, flags de interacciones medicamentosas, score de polifarmacia
- **Imputacion MICE en Pipeline** -- imputacion multiple integrada en el pipeline de sklearn para prevenir fuga de datos
- **Balanceo con SMOTE** -- sobremuestreo sintetico de minoria para abordar el desbalance de clases
- **Ensamble Multi-Modelo** -- LightGBM, XGBoost, Random Forest combinados via VotingClassifier y StackingClassifier
- **Explicabilidad SHAP** -- importancia de features global y a nivel de paciente para interpretabilidad clinica
- **Consideraciones HIPAA/GDPR** -- pipeline de anonimizacion y practicas de manejo de datos alineadas con regulaciones de privacidad

## Relevancia Clinica

La dosificacion incorrecta de warfarina puede tener consecuencias graves:
- **Subdosificacion**: riesgo de tromboembolismo (coagulos sanguineos)
- **Sobredosificacion**: riesgo de hemorragia (sangrado)

Este modelo busca asistir en la prediccion de categorias de dosis apropiadas para apoyar decisiones de dosificacion guiadas por farmacogenomica.

## Como Ejecutar

### 1. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 2. Preparar datos

Obtener el dataset IWPC y colocarlo en el directorio `data/`.

### 3. Entrenar y evaluar

```bash
python preprocess.py --input data/iwpc_warfarin.csv --output data/processed/
python optimize.py --n-trials 100 --model lightgbm
python train.py --config configs/stacking.yaml
python evaluate.py --model checkpoints/stacking_model.pkl
```

## Resultados

| Modelo | Accuracy (CV) | F1 Macro (CV) | Notas |
|--------|---------------|----------------|-------|
| LightGBM | _POR DEFINIR_ | _POR DEFINIR_ | Optimizado con Optuna |
| XGBoost | _POR DEFINIR_ | _POR DEFINIR_ | Optimizado con Optuna |
| Random Forest | _POR DEFINIR_ | _POR DEFINIR_ | Optimizado con Optuna |
| VotingClassifier | _POR DEFINIR_ | _POR DEFINIR_ | Ensamble de votacion suave |
| StackingClassifier | _POR DEFINIR_ | _POR DEFINIR_ | Meta-learner LR |

## IA Responsable y Privacidad

- Los datos de pacientes **nunca se suben** al control de versiones
- El pipeline incluye pasos de **anonimizacion**
- Las explicaciones SHAP apoyan la **transparencia clinica**
- El desarrollo sigue principios de **conciencia HIPAA/GDPR**
- Esta herramienta **no sustituye** el juicio clinico -- siempre consulte a un profesional de salud cualificado
