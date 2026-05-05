# Spam Email Classifier — Implementation Plan

> **Project Goal:** Build a machine learning model that classifies SMS messages as spam or ham (not spam) using Python and scikit-learn.  
> **Timeline:** 2 days | **Difficulty:** Beginner | **Dataset:** UCI SMS Spam (5,574 messages)

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.x |
| Data handling | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| NLP / Text | NLTK, scikit-learn TfidfVectorizer |
| ML Models | Naive Bayes, Logistic Regression, SVM |
| Evaluation | scikit-learn metrics |
| Environment | Google Colab or Jupyter Notebook |
| Version Control | Git, GitHub |

---

## Phase 1 — Environment Setup
**Time estimate: 30 minutes**

- [ ] Open Google Colab at [colab.research.google.com](https://colab.research.google.com) (recommended) or install Jupyter locally
- [ ] Create a new notebook named `spam_classifier.ipynb`
- [ ] Install required libraries:
  ```
  pip install pandas numpy matplotlib seaborn scikit-learn nltk
  ```
- [ ] Import all libraries and download NLTK stopwords
- [ ] Create a GitHub repository named `spam-email-classifier`
- [ ] Push the empty notebook to GitHub as the first commit

---

## Phase 2 — Data Collection & Loading
**Time estimate: 30 minutes**

- [ ] Load the UCI SMS Spam dataset directly from URL (no manual download needed):
  ```
  https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv
  ```
- [ ] Read CSV with `pd.read_csv()` using tab separator and no header
- [ ] Name columns as `label` and `message`
- [ ] Verify shape is `(5572, 2)`
- [ ] Check for null values with `df.isnull().sum()`
- [ ] Print `df.head()` and `df.info()` to understand the structure

---

## Phase 3 — Exploratory Data Analysis (EDA)
**Time estimate: 1 hour**

EDA means looking at your data to find patterns before building any model. The charts from this phase go into your GitHub README.

- [ ] Check label distribution — how many spam vs ham messages?
- [ ] Add a `length` column: `df['length'] = df['message'].apply(len)`
- [ ] **Chart 1:** Bar chart of spam vs ham count → save as `spam_vs_ham.png`
- [ ] **Chart 2:** Histogram of message lengths for spam vs ham → save as `length_distribution.png`
- [ ] Print average message length for spam vs ham
- [ ] Write 2–3 observations from EDA as markdown comments in your notebook, for example:
  - *"Spam messages are on average 3x longer than ham messages"*
  - *"Only 13.4% of the dataset is spam — the data is imbalanced"*

> **Why this matters:** EDA shows interviewers you don't just blindly train models — you understand the data first.

---

## Phase 4 — Text Preprocessing
**Time estimate: 1 hour**

Raw text has noise that confuses ML models. This phase cleans it.

- [ ] Write a `clean_text()` function that does the following in order:
  1. Lowercase all text
  2. Remove punctuation using `string.punctuation`
  3. Remove numbers with `re.sub(r'\d+', '', text)`
  4. Strip leading/trailing whitespace
  5. Remove stop words (common words like "the", "is", "at")
- [ ] Apply `clean_text()` to every row: `df['cleaned'] = df['message'].apply(clean_text)`
- [ ] Print a side-by-side comparison of original vs cleaned message to verify it works
- [ ] Encode labels as numbers: `spam = 1`, `ham = 0` → store in `label_num` column

---

## Phase 5 — Feature Engineering (TF-IDF)
**Time estimate: 45 minutes**

ML models can't read words — they need numbers. TF-IDF converts each message into a vector of numbers based on word importance.

- [ ] Split dataset into train (80%) and test (20%) using `train_test_split`
  - Use `random_state=42` for reproducibility
  - Use `stratify=y` to keep spam/ham ratio the same in both splits
- [ ] Create a `TfidfVectorizer` with:
  - `max_features=5000` (keep only top 5000 words)
  - `ngram_range=(1, 2)` (consider single words and two-word combinations)
- [ ] Fit on training data, transform both train and test:
  - `X_train_tfidf = tfidf.fit_transform(X_train)`
  - `X_test_tfidf = tfidf.transform(X_test)` ← never fit on test data!
- [ ] Print the shape of the resulting feature matrices

> **Key rule:** Always `fit` the vectorizer only on training data. Using test data to fit leaks information and gives falsely high accuracy.

---

## Phase 6 — Model Training
**Time estimate: 45 minutes**

Train three different models so you can compare them — this is much more impressive than training only one.

| Model | Why use it |
|---|---|
| **Naive Bayes** | Fast, works great with text, handles high-dimensional data well |
| **Logistic Regression** | Simple, interpretable, good baseline |
| **SVM (linear)** | Often best performer for text classification |

- [ ] Create a dictionary of all three models
- [ ] Loop through models, train each, and record:
  - Accuracy score
  - ROC-AUC score
- [ ] Print a comparison table of all three models
- [ ] Identify the best-performing model (usually SVM or Naive Bayes)

---

## Phase 7 — Model Evaluation
**Time estimate: 1 hour**

Accuracy alone is not enough — especially with imbalanced data. A model that predicts "ham" every time would get 86% accuracy without learning anything.

- [ ] Print the full `classification_report` for the best model showing:
  - Precision, Recall, F1-score for both Ham and Spam classes
- [ ] Plot and save the **confusion matrix** as `confusion_matrix.png`:
  - True Positives (spam predicted as spam)
  - False Positives (ham predicted as spam — the dangerous kind)
  - True Negatives (ham predicted as ham)
  - False Negatives (spam predicted as ham)
- [ ] Calculate ROC-AUC score — above 0.99 is excellent for this dataset
- [ ] Commit all chart images to GitHub

> **Interview tip:** Be ready to explain the difference between precision and recall. Recall is more important here — missing a spam message (false negative) is less harmful than blocking a legitimate email (false positive).

---

## Phase 8 — Custom Message Testing
**Time estimate: 30 minutes**

- [ ] Write a `predict_message(text)` function that:
  1. Cleans the input text using `clean_text()`
  2. Transforms it using the fitted `tfidf` vectorizer
  3. Predicts with the trained model
  4. Prints the label and confidence percentage
- [ ] Test on at least 6 custom messages — include:
  - 2 obvious spam messages
  - 2 normal messages
  - 2 borderline/tricky messages
- [ ] Screenshot the output for your GitHub README

---

## Phase 9 — Documentation & GitHub
**Time estimate: 1 hour**

This phase is what makes the project look professional on your resume.

- [ ] **Clean up the notebook:**
  - Add markdown cells before each section explaining what it does
  - Make sure all cells run top to bottom without errors
  - Remove any debug/test print statements you don't need
- [ ] **Write `README.md`** with the following sections:
  - Project title and 2-line description
  - Tech stack badges
  - Dataset description
  - Screenshots of EDA charts and confusion matrix
  - How to run the project locally
  - Results table (accuracy, F1, ROC-AUC for all 3 models)
  - What you learned
- [ ] Push final notebook and all saved images to GitHub
- [ ] Add repository description and topic tags: `machine-learning`, `nlp`, `python`, `spam-detection`

---

## Phase 10 — Resume & LinkedIn Update
**Time estimate: 30 minutes**

- [ ] Add project to resume under **Projects** section using this format:
  ```
  Spam Email Classifier — Python, scikit-learn, NLTK                    May 2025
  • Built a Naive Bayes classifier on the UCI SMS dataset (5,574 messages)
  • Applied TF-IDF vectorization; achieved 97.4% accuracy and 96% F1-score
  • Compared 3 models (Naive Bayes, Logistic Regression, SVM); published on GitHub
  ```
- [ ] Add GitHub link next to the project title
- [ ] Update LinkedIn **Featured** section with the GitHub repo link
- [ ] Add skills to LinkedIn: `scikit-learn`, `NLP`, `NLTK`, `TF-IDF`

---

## Day-by-Day Schedule

### Day 1
| Time | Task |
|---|---|
| 0–30 min | Phase 1: Setup + GitHub repo |
| 30–60 min | Phase 2: Load and inspect data |
| 1–2 hrs | Phase 3: EDA + charts |
| 2–3 hrs | Phase 4: Text cleaning function |
| 3–4 hrs | Phase 5: TF-IDF vectorization |

### Day 2
| Time | Task |
|---|---|
| 0–1 hr | Phase 6: Train all 3 models |
| 1–2 hrs | Phase 7: Evaluation + confusion matrix |
| 2–2.5 hrs | Phase 8: Custom message testing |
| 2.5–3.5 hrs | Phase 9: Clean notebook + README |
| 3.5–4 hrs | Phase 10: Resume + LinkedIn update |

---

## Expected Results

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Naive Bayes | ~97.5% | ~0.992 |
| Logistic Regression | ~96.7% | ~0.995 |
| SVM (linear) | ~98.3% | ~0.998 |

---

## Files to Commit to GitHub

```
spam-email-classifier/
├── spam_classifier.ipynb     ← main notebook
├── README.md                 ← project documentation
├── requirements.txt          ← library versions
├── images/
│   ├── spam_vs_ham.png       ← EDA chart
│   ├── length_distribution.png
│   └── confusion_matrix.png
└── .gitignore
```

### `requirements.txt` content
```
pandas
numpy
matplotlib
seaborn
scikit-learn
nltk
```

---

## Key Concepts to Understand Before Interview

| Concept | One-line explanation |
|---|---|
| TF-IDF | Scores words by how unique they are to a document vs the whole dataset |
| Naive Bayes | Assumes all words are independent; fast and great for text |
| Precision | Out of all messages predicted spam, how many actually were spam? |
| Recall | Out of all actual spam messages, how many did we catch? |
| F1-score | Harmonic mean of precision and recall — the balanced metric |
| ROC-AUC | How well the model separates spam from ham across all thresholds |
| Train/test split | Keep test data unseen during training to measure real performance |
| Overfitting | Model memorizes training data but fails on new data |

---

*Built during summer break between 2nd and 3rd year — B.Tech AI/ML, KIIT*
