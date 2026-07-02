# 🫀 Cardiovascular Risk Prediction System

A machine learning system that predicts the presence of heart disease from routine clinical measurements, benchmarking six classification algorithms and deploying the best-performing model behind an interactive Streamlit application.

**[Live Demo](#) · [Analysis Notebook](notebooks/Heart_Disease_Prediction_Analysis.ipynb) · [Dataset: UCI Heart Disease (Cleveland)](https://archive.ics.uci.edu/dataset/45/heart+disease)**

---

## 📌 Overview

Cardiovascular disease is the leading cause of death worldwide. This project explores whether routine clinical measurements — blood pressure, cholesterol, ECG results, exercise test results — can reliably flag patients at risk, using a fully reproducible ML pipeline: EDA → model benchmarking → hyperparameter tuning → evaluation → interpretability → deployment.

| | |
|---|---|
| **Best Model** | Random Forest (tuned via GridSearchCV) |
| **Test ROC-AUC** | 0.912 |
| **Test Recall (Disease class)** | 0.94 |
| **Test Accuracy** | 0.82 |
| **Dataset** | 303 patients, 13 clinical features |

## 🎯 Key Features

- **Exploratory Data Analysis** — class balance, feature distributions by diagnosis, correlation analysis, clinical boxplots
- **Model Benchmarking** — 6 algorithms (Logistic Regression, KNN, SVM, Decision Tree, Random Forest, XGBoost) compared via 5-fold stratified cross-validation
- **Hyperparameter Tuning** — GridSearchCV optimizing ROC-AUC on the strongest candidate
- **Rigorous Evaluation** — accuracy, precision, recall, F1, ROC-AUC, confusion matrix (accuracy alone is misleading for medical screening — recall is prioritized to minimize missed diagnoses)
- **Feature Importance** — surfaces the clinical markers driving predictions, cross-checked against cardiology domain knowledge
- **Deployment** — trained pipeline serialized with `joblib` and served through a Streamlit web app for real-time predictions

## 🛠️ Tech Stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `Matplotlib` / `Seaborn` · `Streamlit` · `Jupyter`

## 📁 Project Structure

```
heart-disease-project/
├── data/
│   └── heart_disease_data.csv          # UCI Heart Disease dataset (Cleveland subset)
├── notebooks/
│   └── Heart_Disease_Prediction_Analysis.ipynb   # Full EDA → modeling → evaluation pipeline
├── models/
│   ├── heart_disease_model.pkl         # Trained, tuned Random Forest classifier
│   ├── scaler.pkl                      # Fitted StandardScaler
│   └── feature_names.pkl               # Feature ordering used at inference time
├── assets/                             # Exported charts (EDA, evaluation, feature importance)
├── app.py                              # Streamlit prediction app
├── requirements.txt
└── README.md
```

## 📊 Model Comparison

| Model | Test Accuracy | ROC-AUC | F1-Score |
|---|---|---|---|
| **Random Forest** | **0.836** | **0.913** | **0.865** |
| K-Nearest Neighbors | 0.820 | 0.890 | 0.845 |
| Support Vector Machine | 0.820 | 0.883 | 0.849 |
| Logistic Regression | 0.803 | 0.869 | 0.833 |
| XGBoost | 0.803 | 0.857 | 0.833 |
| Decision Tree | 0.787 | 0.801 | 0.817 |

*Random Forest was selected and further tuned with GridSearchCV, reaching 0.82 accuracy / 0.912 ROC-AUC / 0.94 recall on the held-out test set (see notebook Section 6). Full reproducible results are generated live in the notebook — see Section 4.*

## 🔍 Top Predictive Features

1. **cp** — Chest pain type
2. **ca** — Number of major vessels blocked
3. **thalach** — Maximum heart rate achieved
4. **oldpeak** — ST depression induced by exercise
5. **thal** — Thalassemia result

These align with established cardiology risk indicators, giving the model clinical face-validity beyond its raw metrics.

## 🚀 Running Locally

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/heart-disease-prediction.git
cd heart-disease-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3a. Explore the analysis notebook
jupyter notebook notebooks/Heart_Disease_Prediction_Analysis.ipynb

# 3b. Or launch the prediction app
streamlit run app.py
```

## ⚕️ Disclaimer

This project is an educational / portfolio demonstration of an end-to-end machine learning workflow. It is **not** a certified diagnostic tool and must never be used as a substitute for professional medical advice.

## 👤 Author

**Nilesh** — Department of Information Science & Engineering, NMIT Bengaluru (VTU)

---
⭐ If you found this project useful, consider starring the repo!
