import streamlit as st
import pandas as pd

from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data (required for Streamlit Cloud)
import nltk

try:
    nltk.data.find('tokenizers/punkt')
except:
    nltk.download('punkt')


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
        return " ".join([ps.stem(word) for word in text.split()])

    books['tags'] = books['tags'].apply(stem)

    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(books['tags']).toarray()

    similarity = cosine_similarity(vectors)

    return books, similarity

books, similarity = preprocess_data(books)

# -----------------------------
# Recommendation Function
# -----------------------------
def recommend(book_name):
    if book_name not in books['title'].values:
        return ["Book not found in dataset"]

    index = books[books['title'] == book_name].index[0]
    distances = similarity[index]

    book_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    return [books.iloc[i[0]].title for i in book_list]

# -----------------------------
# Streamlit UI
# -----------------------------
selected_book = st.selectbox(
    "Select a book",
    books['title'].values
)

if st.button("Recommend"):
    recommendations = recommend(selected_book)

    st.subheader("Recommended Books:")
    for book in recommendations:
        st.write("👉", book)

