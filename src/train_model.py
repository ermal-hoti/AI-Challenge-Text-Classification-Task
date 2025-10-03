# train_model.py
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn import metrics
import joblib

# Gjej folderin ku ndodhet ky file (train_model.py)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Rrugët për ruajtjen e modeleve
NB_MODEL_PATH = os.path.join(BASE_DIR, "nb_model.pkl")
SVM_MODEL_PATH = os.path.join(BASE_DIR, "svm_model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")

# 1. Leximi i dataset-it
df = pd.read_csv("../data/spam.csv", sep="\t", encoding="latin-1", names=["label", "text"])
df = df.dropna()

print("Shembull nga dataset-i:")
print(df.head())

# 2. Ndaje dataset-in në train/test
X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Vektorizimi i tekstit
vectorizer = CountVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. Trajnimi i modeleve
# --- Naive Bayes ---
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)
y_pred_nb = nb_model.predict(X_test_vec)

print("\n--- Rezultatet e Naive Bayes ---")
print("Saktësia:", metrics.accuracy_score(y_test, y_pred_nb))
print(metrics.classification_report(y_test, y_pred_nb))

# --- SVM ---
svm_model = LinearSVC()
svm_model.fit(X_train_vec, y_train)
y_pred_svm = svm_model.predict(X_test_vec)

print("\n--- Rezultatet e SVM ---")
print("Saktësia:", metrics.accuracy_score(y_test, y_pred_svm))
print(metrics.classification_report(y_test, y_pred_svm))

# 5. Ruajtja e modeleve dhe vectorizer-it
joblib.dump(nb_model, NB_MODEL_PATH)
joblib.dump(svm_model, SVM_MODEL_PATH)
joblib.dump(vectorizer, VECTORIZER_PATH)

print(f"\n✅ Modelet u trajnuan dhe u ruajtën në folderin src/ si:")
print(" - nb_model.pkl (Naive Bayes)")
print(" - svm_model.pkl (SVM)")
print(" - vectorizer.pkl (Vectorizer)")
