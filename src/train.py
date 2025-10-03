import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
import joblib
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import clean_text


# Load dataset
df = pd.read_csv("../data/spam.csv", sep='\t', header=None, names=["label","text"])
df.columns = ["label", "text"]

# Preprocess
df["clean_text"] = df["text"].apply(clean_text)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"], test_size=0.2, random_state=42
)

# Vectorize
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train models
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_vec, y_train)

# Save models & vectorizer
joblib.dump(nb_model, "nb_model.pkl")
joblib.dump(lr_model, "lr_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Models trained and saved successfully!")
