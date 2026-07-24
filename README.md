# 📧 Spam Email Detector

Machine learning project that classifies SMS/email messages as **Spam** or **Ham**,
built with TF-IDF + Logistic Regression / Naive Bayes / SVM (best model auto-selected
via `GridSearchCV`), with a full Jupyter notebook and two GUIs.

## ✨ Results
- **Accuracy:** 97.3% on held-out test data
- **F1-score (spam class):** ~0.89
- Model comparison, hyperparameter tuning, and full evaluation (confusion matrix, ROC-AUC) in the notebook

## 📁 Files
| File | Description |
|---|---|
| `spam_email_detect_improved.ipynb` | Full notebook: EDA, text cleaning, model comparison, tuning, evaluation |
| `mail_data.csv` | Dataset (SMS Spam Collection) |
| `spam_detector_pipeline.joblib` | Trained scikit-learn pipeline (TF-IDF + best model) |
| `spam_detector_gui.html` | Interactive browser GUI — runs 100% client-side, no server needed |
| `spam_detector_desktop.py` | Desktop GUI (Tkinter) — loads the saved `.joblib` model |

## 🚀 Usage

### Notebook
```bash
pip install -r requirements.txt
jupyter notebook spam_email_detect_improved.ipynb
```

### Web GUI
Just open `spam_detector_gui.html` in any browser — no installation needed.

### Desktop GUI
```bash
pip install -r requirements.txt
python spam_detector_desktop.py
```

## 🧠 How it works
1. Text cleaning: lowercase, remove URLs/emails/numbers/punctuation, remove stopwords, lemmatize
2. Vectorization with TF-IDF (unigrams + bigrams)
3. Compare Naive Bayes, Logistic Regression, Linear SVM, and Random Forest via 5-fold cross-validation
4. Hyperparameter tuning with `GridSearchCV`
5. Final pipeline saved with `joblib` for reuse/deployment

## 📊 Dataset
[SMS Spam Collection Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) — 5,574 labeled SMS messages.

## 📝 License
MIT
