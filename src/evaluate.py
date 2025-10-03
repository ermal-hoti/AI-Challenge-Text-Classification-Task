import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import joblib
from preprocessing import clean_text

# Load dataset 
df = pd.read_csv("../data/spam.csv", sep='\t', header=None, names=["label","text"])

# Clean text
df["clean_text"] = df["text"].apply(clean_text)

# Split X dhe y
X = df["clean_text"]
y = df["label"]


vectorizer = joblib.load("vectorizer.pkl")
model = joblib.load("lr_model.pkl")  # ose 'nb_model.pkl'

X_vec = vectorizer.transform(X)

# Predict, print report
y_pred = model.predict(X_vec)
print(classification_report(y, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y, y_pred))
