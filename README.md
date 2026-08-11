# 🫀 HeartGuard AI — Early Cardiovascular Disease Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.36-red)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.5-orange)
![License](https://img.shields.io/badge/License-MIT-green)

A polished, production-ready web app that uses a trained Decision Tree classifier to predict cardiovascular disease risk from patient health and lifestyle data.

---

## ✨ Features

- **Beautiful dark UI** with glassmorphism cards and animated result banners
- **Live BMI calculation** with classification (Underweight / Normal / Overweight / Obese)
- **Blood pressure categorisation** (Normal → Stage 2 Hypertension)
- **Modifiable risk-factor tracker** with a live progress bar
- **Probability confidence bar** (if the model supports `predict_proba`)
- **Personalised health tips** generated from the user's specific inputs
- **Input validation** (e.g., systolic BP must exceed diastolic)
- Fully responsive two-column layout

---

## 🚀 Running Locally

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Early-Disease-Detection.git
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

### Option 1 — Streamlit Community Cloud (Free, Recommended)

1. Push your repo to **GitHub** (make sure `app.py`, `model.pkl`, `scaler.pkl`, and `requirements.txt` are all committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **"New app"** → select your repo, branch (`main`), and set the main file to `app.py`.
4. Click **"Deploy"**. Your app gets a public URL like `https://<your-app>.streamlit.app` in ~2 minutes.

> ✅ **No credit card required. Free tier supports public apps with up to 1 GB RAM.**

---

### Option 2 — Render (Free tier available)

1. Create a free account at [render.com](https://render.com).
2. New → **Web Service** → connect your GitHub repo.
3. Set:
   - **Runtime**: Python 3
   - **Build command**: `pip install -r requirements.txt`
   - **Start command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Click **Deploy**.

---

### Option 3 — Railway

1. Sign up at [railway.app](https://railway.app).
2. New Project → **Deploy from GitHub repo**.
3. Add a `Procfile` to the repo root:
   ```
   web: streamlit run app.py --server.port $PORT --server.address 0.0.0.0
   ```
4. Railway auto-detects Python and deploys.

---

### Option 4 — Docker (any cloud provider)

Create a `Dockerfile`:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

Build and run:
```bash
docker build -t heartguard-ai .
docker run -p 8501:8501 heartguard-ai
```

Deploy the image to **AWS ECS**, **Google Cloud Run**, **Azure Container Apps**, or **Fly.io**.

---

## 📁 Project Structure

```
Early-Disease-Detection/
├── app.py                        # Streamlit web application
├── model.pkl                     # Trained Decision Tree model
├── scaler.pkl                    # Feature scaler
├── Data_file.csv                 # Training dataset
├── Early Disease Detection Model.ipynb   # Model training notebook
├── requirements.txt              # Python dependencies
└── README.md
```

---

## 🧠 Model Details

| Model                 | Accuracy |
| --------------------- | -------: |
| Logistic Regression   |   ~72%   |
| KNN                   |   ~63%   |
| SVM                   |   ~72%   |
| **Decision Tree (Tuned)** | **~73%** |

**Best hyperparameters** (GridSearchCV):  
`criterion='gini'`, `max_depth=5`, `min_samples_split=2`

---

## ⚕️ Disclaimer

This tool is for **informational and educational purposes only**. It does not constitute medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical concerns.

---

## 🛠️ Tech Stack

- **Frontend / Backend**: [Streamlit](https://streamlit.io)
- **ML**: scikit-learn, pandas, NumPy, joblib
- **Visualisation**: Custom CSS animations & HTML components
