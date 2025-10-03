
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
import nltk


nltk.download("stopwords")


df = pd.read_csv("../data/spam.csv", encoding="latin-1", sep="\t", header=None, names=["label", "message"])


print("----- Shembull të dhënash -----")
print(df.head())

# rreshtat dhe kolonat
print("\nForma e dataset-it:", df.shape)

#  vlerat bosh
print("\nVlerat bosh për kolonë:")
print(df.isnull().sum())

# Numërimi i mesazheve spam vs ham
print("\nNumri i mesazheve sipas klasës:")
print(df["label"].value_counts())

#  grafika i klasave
sns.countplot(x="label", data=df)
plt.title("Distribucioni i klasave (Ham vs Spam)")
plt.show()

# Gjatësia e mesazheve
df["message_length"] = df["message"].apply(len)

print("\nStatistika të gjatësisë së mesazheve:")
print(df.groupby("label")["message_length"].describe())

# Histogram për gjatësinë e mesazheve
plt.figure(figsize=(10,6))
sns.histplot(data=df, x="message_length", hue="label", bins=50, kde=True)
plt.title("Shpërndarja e gjatësisë së mesazheve")
plt.show()


from collections import Counter

def get_top_words(messages, n=10):
    # bashko të gjitha mesazhet
    all_text = " ".join(messages).lower()
    # ndaj në fjalë
    words = all_text.split()
    # numëro fjalët
    counter = Counter(words)
    return counter.most_common(n)

print("\n🔹 Top 10 fjalët më të përdorura në mesazhet HAM:")
print(get_top_words(df[df['label'] == 'ham']['message']))

print("\n🔹 Top 10 fjalët më të përdorura në mesazhet SPAM:")
print(get_top_words(df[df['label'] == 'spam']['message']))
