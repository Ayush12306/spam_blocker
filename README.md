# Spam Email Classifier

End-to-end spam detection for SMS/email text using Python and scikit-learn, with:
- a training pipeline,
- saved model artifacts,
- a local Streamlit app, and
- a Vercel-ready frontend + Python API deployment setup.

## Highlights
- Trains and compares **Naive Bayes**, **Logistic Regression**, and **Linear SVM**
- Uses **TF-IDF** (`max_features=5000`, `ngram_range=(1,2)`)
- Persists best model + vectorizer for reuse
- Includes EDA visual outputs and confusion matrix
- Provides production-style `/api/predict` endpoint for deployment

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
This repo is configured to deploy as one Vercel project:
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

## Expected Outputs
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
- Best model selection order: ROC-AUC -> F1 -> Accuracy -> model name
