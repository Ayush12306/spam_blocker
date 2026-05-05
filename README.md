# Spam Email Classifier

An end-to-end SMS spam detection project using Python and scikit-learn.  
It includes EDA visuals, text preprocessing, model comparison, and saved inference artifacts.

## Tech Stack
- Python 3
- pandas, numpy
- matplotlib, seaborn
- nltk
- scikit-learn

## Dataset
- UCI SMS Spam Collection (loaded from):
  - `https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv`
- Expected shape: approximately 5,572 rows and 2 columns (`label`, `message`)

## Project Structure
- `notebooks/spam_classifier.ipynb` - notebook walkthrough
- `src/` - reusable modules (`data_loading`, `preprocessing`, `training`, `evaluation`, `inference`)
- `run_pipeline.py` - end-to-end runnable script
- `images/` - saved EDA and confusion matrix plots
- `artifacts/` - serialized model/vectorizer and metrics output

## How To Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run end-to-end pipeline:
   ```bash
   python run_pipeline.py
   ```
3. Launch frontend app:
   ```bash
   streamlit run app.py
   ```
4. (Optional) Open notebook:
   - `notebooks/spam_classifier.ipynb`

## Expected Outputs
- `images/spam_vs_ham.png`
- `images/length_distribution.png`
- `images/confusion_matrix.png`
- `artifacts/best_model.joblib`
- `artifacts/tfidf.joblib`
- `artifacts/metrics_summary.json`
- `artifacts/sample_predictions.json`

## Model Comparison
The pipeline trains and compares:
- Naive Bayes
- Logistic Regression
- Linear SVM

Selection is deterministic by sorting on:
1. ROC-AUC
2. F1 score
3. Accuracy
4. Model name (tie-break)

## Notes
- TF-IDF is fit on training data only to avoid data leakage.
- Labels are encoded as `ham=0` and `spam=1`.
