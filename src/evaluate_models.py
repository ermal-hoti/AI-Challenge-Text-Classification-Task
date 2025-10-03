# evaluate_models.py
import os
import pandas as pd
import joblib
from sklearn import metrics
from sklearn.model_selection import train_test_split

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NB_MODEL_PATH = os.path.join(BASE_DIR, "nb_model.pkl")
SVM_MODEL_PATH = os.path.join(BASE_DIR, "svm_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")

# Dataset
df = pd.read_csv("../data/spam.csv", sep="\t", encoding="latin-1", names=["label", "text"])
df = df.dropna()

X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


vectorizer = joblib.load(VECTORIZER_PATH)
nb_model = joblib.load(NB_MODEL_PATH)
svm_model = joblib.load(SVM_MODEL_PATH)


X_test_vec = vectorizer.transform(X_test)


y_pred_nb = nb_model.predict(X_test_vec)
y_pred_svm = svm_model.predict(X_test_vec)


results = {
    "Model": ["Naive Bayes", "SVM"],
    "Accuracy": [
        metrics.accuracy_score(y_test, y_pred_nb),
        metrics.accuracy_score(y_test, y_pred_svm),
    ],
    "Precision": [
        metrics.precision_score(y_test, y_pred_nb, pos_label="spam"),
        metrics.precision_score(y_test, y_pred_svm, pos_label="spam"),
    ],
    "Recall": [
        metrics.recall_score(y_test, y_pred_nb, pos_label="spam"),
        metrics.recall_score(y_test, y_pred_svm, pos_label="spam"),
    ],
    "F1-score": [
        metrics.f1_score(y_test, y_pred_nb, pos_label="spam"),
        metrics.f1_score(y_test, y_pred_svm, pos_label="spam"),
    ],
}

df_results = pd.DataFrame(results)
print("\n📊 Krahasimi i modeleve:\n")
print(df_results.to_string(index=False))
