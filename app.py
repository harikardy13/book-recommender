import streamlit as st
import pandas as pd
import nltk
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Safe NLTK setup for Streamlit Cloud
# -----------------------------
try:
    from nltk.stem.porter import PorterStemmer
except:
    nltk.download('punkt')
    from nltk.stem.porter import PorterStemmer

# -----------------------------
# Streamlit Title
# -----------------------------
st.title("📚 Book Recommendation System")

# -----------------------------
# Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    books = pd.read_csv("books.xls")
    books = books[['title','authors','categories','description']]
    books.dropna(inplace=True)
    return books

books = load_data()

# -----------------------------
# NLP Processing
# -----------------------------
@st.cache_data
def preprocess_data(books):
    books['tags'] = books['title'] + " " + books['authors'] + " " + books['categories'] + " " + books['description']
    books['tags'] = books['tags'].str.lower()

    ps = PorterStemmer()

    def stem(text):
        return " ".join([ps.stem(word) for]()
