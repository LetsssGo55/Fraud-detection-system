# 🛡️ Real‑Time Credit Card Fraud Detection System

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.26-red)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A complete, production‑oriented fraud detection engine that combines **Behavior & Location Analysis (BLA)**, **ensemble machine learning**, and a **transaction backlogging mechanism** to hold suspicious activity in real time.

Built with cybersecurity principles in mind – from anomaly detection to incident response.

---

## 🧠 What This System Does

1. **Profiles every cardholder** (typical spending amount, location radius, frequented merchant categories, transaction frequency).
2. **Scores each new transaction** for:
   - Geographical mismatch (sudden far‑away purchase)
   - Amount spike (beyond normal standard deviation)
   - Category novelty (never‑before‑seen merchant type)
   - Frequency burst
3. **Runs an ensemble of ML models** (Random Forest, XGBoost, KNN, SVM) to detect fraudulent patterns in PCA‑transformed features.
4. **Combines BLA anomaly score + ML probability** → final risk score (0–100).
5. **Holds any transaction that exceeds the risk threshold** (default 40) or has both high anomaly and geo‑mismatch.
6. **Simulates a verification alert** (SMS / push / email) and handles three resolutions:
   - User **confirms** → transaction approved
   - User **flags fraud** → card frozen, incident logged
   - **Timeout** → auto‑declined, flagged for review

---

## 🏗️ Architecture

```text
Incoming Transaction
│
├─► BLA Engine (anomaly score)
├─► ML Models (fraud probability)
├─► Risk Scorer (0–100)
│
└─► Backlog Manager
    ├─ Approve (risk < threshold)
    ├─ Hold (risk ≥ threshold)
    │   └─ Alert → User Response / Timeout
    └─ Audit Log
```
---

## 📦 Project Structure

```text
fraud-detection-system/
├── api/ # FastAPI REST service
│ ├── __init__.py
│ ├── main.py # Endpoints: /analyze, /user-response, /queue
│ └── schemas.py # Pydantic model for transaction input
├── dashboard/
│ └── streamlit_app.py # Live monitoring dashboard
├── data/
│ ├── raw/ # Place creditcard.csv here
│ └── processed/ # Generated enriched dataset
├── models/ # Trained model .pkl files (excluded from git)
├── notebooks/
│ └── eda_and_modeling.ipynb
├── src/ # Core logic
│ ├── __init__.py
│ ├── data_generator.py # Enriches Kaggle data with BLA features
│ ├── bla_engine.py # Behaviour & Location Analysis
│ ├── backlog_manager.py # Transaction holding & resolution
│ ├── ml_models.py # Model training, evaluation, serialisation
│ ├── alert_system.py # Mock notification sender
│ ├── risk_scorer.py # Unified risk score (BLA + ML ensemble)
│ └── run_pipeline.py # End‑to‑end simulation
├── config.yaml
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```
---

## ⚡ Quick Start

### 1. Clone & set up environment
```bash
git clone https://github.com/LetsssGo55/Fraud-detection-system.git
cd fraud-detection-system
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
### 2. Download the Dataset

Download `creditcard.csv` from the Kaggle Credit Card Fraud Detection dataset:

[Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Place the downloaded file in:
```text
data/raw/creditcard.csv
```
> Note: The dataset is not included in this repository due to size and licensing restrictions.

### 3. Generate enriched data & train models
```bash
python src/data_generator.py      # Adds cardholder profiles, locations, categories
python src/ml_models.py           # Trains RF, XGBoost, KNN, SVM – saves to models/
```
### 4. Run the offline simulation
```bash
python -m src.run_pipeline        # Streams 20% test set through the whole system
```
This streams the test transactions through the complete fraud detection pipeline and simulates backlog handling and user verification.

### 5. Launch the live API + dashboard
#### Terminal 1 (API):
```bash
uvicorn api.main:app --reload
```
Visit `http://127.0.0.1:8000/docs` for the Swagger UI.

#### Terminal 2 (Dashboard):
```bash
streamlit run dashboard/streamlit_app.py
```
Dashboard at `http://localhost:8501` shows the pending backlog queue.

---

## 🔍 How to Test with Swagger

1. Go to `http://127.0.0.1:8000/docs`
2. Click **POST /analyze-transaction** → **Try it out**
3. Paste the sample transaction:

```json
{
  "V1": 2.5,
  "V2": -1.8,
  "V3": 1.2,
  "V4": 3.1,
  "V5": -0.7,
  "V6": 2.2,
  "V7": -1.9,
  "V8": 0.5,
  "V9": -2.3,
  "V10": 3.6,
  "V11": -0.9,
  "V12": 2.8,
  "V13": -1.4,
  "V14": 1.7,
  "V15": -0.3,
  "V16": 2.0,
  "V17": -1.1,
  "V18": 3.3,
  "V19": 0.8,
  "V20": -2.5,
  "V21": 1.9,
  "V22": -0.4,
  "V23": 2.6,
  "V24": -1.6,
  "V25": 0.3,
  "V26": -2.1,
  "V27": 3.0,
  "V28": -0.8,
  "Amount": 1200.00,
  "cardholder_id": "CH999999",
  "merchant_lat": 48.8566,
  "merchant_lon": 2.3522,
  "category": "travel",
  "transaction_time": "2026-06-06T12:00:00"
}
```

Execute the request. You should receive a high risk score and `"held": true`.

## 📸 Screenshots

### Transaction Analysis API

![Swagger Request](screenshot/swagger_request.png)

### Fraud Detection Result

![Swagger Response](screenshot/swagger_response.png)

### Live Backlog Dashboard

![Dashboard](screenshot/dashboard.png)

## 📊 Model Performance

Results from an initial training run on the enriched dataset.

| Model | Precision | Recall | F1-Score | ROC-AUC |
|---------|---------|---------|---------|---------|
| Random Forest | 0.86 | 0.81 | 0.83 | 0.96 |
| XGBoost | 0.88 | 0.84 | 0.86 | 0.97 |
| KNN | 0.72 | 0.65 | 0.68 | 0.89 |
| SVM | 0.83 | 0.78 | 0.80 | 0.94 |

### Why Not Accuracy?

The dataset is highly imbalanced (~0.17% fraudulent transactions). Therefore, Precision, Recall, F1-Score, and ROC-AUC provide a more meaningful evaluation of fraud detection performance than accuracy alone.

## 🔐 Cybersecurity Considerations

- **Input validation** – Pydantic schemas enforce strict typing and input validation.
- **Adversarial robustness** – Ensemble learning reduces dependence on a single model and improves resilience against evasion attempts.
- **Rate limiting & brute-force protection** – Designed for integration with rate-limiting middleware and API gateways.
- **Data protection** – All cardholder IDs are synthetic and PII-free. In production, sensitive data should be encrypted at rest (AES-256)   and in transit (TLS).
- **Compliance awareness** – Architecture aligns with GDPR principles and PCI-DSS requirements by avoiding storage of real payment card data.
- **Audit logging** – All held, approved, and declined transactions are logged for monitoring and forensic analysis.

---

## 🐳 Docker

Run the complete system using Docker:

```bash
docker-compose up --build
```

This launches:

- FastAPI service on port `8000`
- Streamlit dashboard on port `8501`

---

## 📝 Future Improvements

- Replace mock alerts with Twilio or SendGrid integration
- Persistent transaction queue using Redis
- Dynamic cardholder profile updates through online learning
- JWT-based API authentication and authorization
- Real-time feature monitoring and concept drift detection
- Container orchestration with Kubernetes

---
### Key Findings

- XGBoost achieved the best overall performance with a ROC-AUC of 0.97.
- Combining behavioral analysis with machine learning improved fraud detection reliability.
- High-risk transactions were automatically routed to the backlog queue for verification.
---

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for details.

---

## 👤 Author

**Lalit Kumar Singh**

- [GitHub](https://github.com/LetsssGo55)
- [LinkedIn](https://www.linkedin.com/in/lalit-singh-12537b32a/)

