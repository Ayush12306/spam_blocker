# Spam Email Classifier

[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6-orange)](https://scikit-learn.org/)
[![Vercel Ready](https://img.shields.io/badge/Deploy-Vercel-black)](https://vercel.com/)
[![API](https://img.shields.io/badge/API-Flask-lightgrey)](https://flask.palletsprojects.com/)
[![Frontend](https://img.shields.io/badge/Frontend-Static%20HTML%2FJS-brightgreen)](#)

Production-style NLP spam classifier for SMS/email text with:
- model training + evaluation pipeline,
- saved inference artifacts (`joblib`),
- local Streamlit demo app,
- Vercel-ready static frontend + Python serverless API.

**Tags:** `machine-learning` `nlp` `spam-detection` `text-classification` `scikit-learn` `tf-idf` `flask` `vercel`

## Architecture Wireframe
```text
┌────────────────────┐
│   User (Browser)   │
└─────────┬──────────┘
          │ POST /api/predict
          ▼
┌────────────────────┐
│ Static Frontend UI │  (web/index.html)
└─────────┬──────────┘
          │
          ▼
┌────────────────────────────────────┐
│ Vercel Python Serverless Function │  (api/predict.py)
│  - validate request               │
│  - lazy-load model/vectorizer     │
│  - run preprocess + inference     │
└─────────┬──────────────────────────┘
          │
          ▼
┌────────────────────────────────────┐
│      artifacts/*.joblib           │
│  - best_model.joblib              │
│  - tfidf.joblib                   │
└────────────────────────────────────┘
```

## Model Performance

### Dataset Summary
| Metric | Value |
|---|---:|
| Total messages | 5,572 |
| Features | 2 (`label`, `message`) |
| Labels | ham, spam |
| Null labels | 0 |
| Null messages | 0 |

### Model Comparison (Test Split)
| Model | Accuracy | F1 (Spam) | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression (selected) | 0.9695 | 0.8712 | 0.9866 |
| Linear SVM | 0.9848 | 0.9404 | 0.9861 |
| Naive Bayes | 0.9686 | 0.8669 | 0.9825 |

### Best Model Classification Report
```text
              precision    recall  f1-score   support

         ham       0.97      1.00      0.98       966
        spam       1.00      0.77      0.87       149

    accuracy                           0.97      1115
   macro avg       0.98      0.89      0.93      1115
weighted avg       0.97      0.97      0.97      1115
```

## Graphs & Visualizations
### Label Distribution
![Spam vs Ham Distribution](images/spam_vs_ham.png)

### Message Length Distribution
![Length Distribution](images/length_distribution.png)

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

## Tech Stack
Python, pandas, numpy, scikit-learn, nltk, matplotlib, seaborn, Flask, Streamlit

## Dataset
- Source: UCI SMS Spam Collection  
  `https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv`
- Shape: ~5,572 rows, 2 columns (`label`, `message`)

## Project Layout
```text
spam_blocker/
|-- api/                    # Vercel Python API
|-- web/                    # Static frontend for Vercel
|-- src/                    # Reusable ML modules
|-- notebooks/              # Notebook walkthrough
|-- artifacts/              # Saved model/vectorizer/metrics
|-- images/                 # EDA + evaluation plots
|-- run_pipeline.py         # Train + evaluate + save artifacts
|-- app.py                  # Local Streamlit frontend
|-- vercel.json             # Vercel routes/build config
```

## Local Development
```bash
pip install -r requirements.txt
python run_pipeline.py
streamlit run app.py
```

## Vercel Deployment (Frontend + Backend)
- `/` -> static web UI
- `/api/predict` -> Python serverless inference API

```bash
npm i -g vercel
vercel login
vercel dev
vercel
vercel --prod
```

Vercel runtime dependencies are in `requirements-vercel.txt`.

## API Contract
**Endpoint:** `POST /api/predict`

**Request**
```json
{ "text": "Your SMS or email text" }
```

**Success**
```json
{
  "label": "spam",
  "confidence": 97.35,
  "spam_probability": 97.35,
  "cleaned_text": "your cleaned message"
}
```

**Error**
```json
{
  "error": "bad_request",
  "message": "Field 'text' cannot be empty."
}
```

## Outputs
- `images/spam_vs_ham.png`
- `images/length_distribution.png`
- `images/confusion_matrix.png`
- `artifacts/best_model.joblib`
- `artifacts/tfidf.joblib`
- `artifacts/metrics_summary.json`
- `artifacts/sample_predictions.json`

## Modeling Notes
- Labels: `ham=0`, `spam=1`
- TF-IDF is fit on training data only (leakage-safe)
- Selection priority: ROC-AUC -> F1 -> Accuracy -> model name
