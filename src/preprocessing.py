import re
import nltk
from nltk.corpus import stopwords

# Shkarko stopwords vetëm herën e parë
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))

def clean_text(text):
    """
    Funksion për të pastruar tekstin:
    - e bën lowercase
    - heq karaktere të veçanta
    - heq stopwords
    """
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = " ".join([w for w in text.split() if w not in stop_words])
    return text
