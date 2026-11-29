# 🫀 HeartGuard AI — Early Cardiovascular Disease Detection

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.53-red)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-orange)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.6-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

A production-ready web app that uses a trained **XGBoost classifier** to predict cardiovascular disease risk from patient health and lifestyle data — no country input required, works on any age.

🔗 **Live demo**: [heartguard-ai.streamlit.app](https://early-disease-detection-manasveejain.streamlit.app)

---

## ✨ Features

- **Dark glassmorphism UI** with animated result banners
- **Free-type age input** — type any age directly, no slider restriction
- **Live BMI calculation** with classification (Underweight / Normal / Overweight / Obese)
- **Blood pressure categorisation** (Normal → Stage 2 Hypertension)
- **Modifiable risk-factor tracker** with a live progress bar
- **Probability confidence bar** showing the model's disease probability score
- **Personalised health tips** generated from the user's specific inputs
- **Input validation** (systolic BP must exceed diastolic)
- Fully responsive two-column layout

---

## 🚀 Running Locally

```bash
# 1. Clone the repository
git clone https://github.com/Manasveejain/Early-Disease-Detection.git
cd Early-Disease-Detection

# 2. Create and activate a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

The app opens at **http://localhost:8501** by default.

---

## ☁️ Deployment

### Streamlit Community Cloud (Free, Recommended)

1. Push your repo to **GitHub** (ensure `app.py`, `xgb_best_model.pkl`, and `requirements.txt` are committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app** → select your repo, branch (`main`), and set the main file to `app.py`.
4. Click **Deploy**. Your app gets a public URL in ~2 minutes.

> ✅ No credit card required. Free tier supports public apps with up to 1 GB RAM.

---

### Docker (any cloud provider)

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t heartguard-ai .
docker run -p 8501:8501 heartguard-ai
```

Deploy the image to **AWS ECS**, **Google Cloud Run**, **Azure Container Apps**, or **Fly.io**.

---

### Render / Railway

**Render:**
- New → Web Service → connect your GitHub repo
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`

**Railway:** Add a `Procfile` to the repo root:
```
web: streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

---

## 📁 Project Structure

```
Early-Disease-Detection/
├── app.py                              # Streamlit web application
├── xgb_best_model.pkl                  # Trained XGBoost model
├── model_metadata.json                 # Model metrics and feature info
├── Data_file.csv                       # Training dataset (70,000 records)
├── Early_Disease_Detection_Model.ipynb # Model training notebook
├── requirements.txt                    # Python dependencies
├── runtime.txt                         # Python version for deployment
└── README.md
```

---

## 🧠 Model Details

The final model is an **XGBoost classifier** selected after comparing multiple algorithms.

| Model               | Accuracy | ROC-AUC |
|---------------------|:--------:|:-------:|
| Logistic Regression |  ~72%    |   —     |
| KNN                 |  ~63%    |   —     |
| SVM                 |  ~72%    |   —     |
| Decision Tree       |  ~73%    |   —     |
| **XGBoost (final)** | **72.86%** | **79.55%** |

**Test set performance:**

| Metric    | Score  |
|-----------|-------:|
| Accuracy  | 72.86% |
| ROC-AUC   | 79.55% |
| Precision | 75.18% |
| Recall    | 67.40% |
| F1-Score  | 71.08% |

### Feature Engineering Pipeline

The model uses **19 features** engineered from raw inputs:

| Feature | Description |
|---|---|
| `age` | Age in years |
| `gender` | Biological sex (1 = Female, 2 = Male) |
| `height` | Height in cm |
| `weight` | Weight in kg |
| `ap_hi` / `ap_lo` | Systolic / Diastolic blood pressure |
| `cholesterol` | 1 = Normal, 2 = Above normal, 3 = Well above normal |
| `gluc` | Glucose level (same scale as cholesterol) |
| `smoke` / `alco` / `active` | Lifestyle binary flags |
| `BMI` | Derived from weight and height |
| `pulse_pressure` | `ap_hi − ap_lo` |
| `mean_arterial_pressure` | `ap_lo + pulse_pressure / 3` |
| `hypertension_stage` | 0–3 ordinal encoding |
| `bmi_category` | 0–3 ordinal encoding |
| `age_group` | 0–5 ordinal encoding |
| `age_x_cholesterol` | Interaction term |
| `bmi_x_ap_hi` | Interaction term |

Continuous features are **StandardScaler-normalised**. Country and occupation are dropped — the model is geography-agnostic.

---

## 🛠️ Tech Stack

| Layer | Library |
|---|---|
| App / UI | [Streamlit](https://streamlit.io) 1.53 |
| ML model | [XGBoost](https://xgboost.readthedocs.io) 3.2 |
| Data processing | pandas 2.3, NumPy 2.0 |
| Model persistence | joblib 1.5 |
| Preprocessing | scikit-learn 1.6 (StandardScaler — stats hard-coded at runtime) |

---

## ⚕️ Disclaimer

This tool is for **informational and educational purposes only**. It does not constitute medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical concerns.
