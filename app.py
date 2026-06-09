import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
import streamlit as st
import gc

# ── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Book Recommender",
    page_icon="📚",
    layout="centered"
)

# ── LOAD DATA ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    ratings = pd.read_csv('Ratings.csv', encoding='latin-1', low_memory=False)
    books = pd.read_csv('Books_filtered.csv.gz', compression='gzip', low_memory=False)
    return ratings, books

# ── HELPER FUNCTIONS ──────────────────────────────────────────────────────────
def find_book_isbn(book_title, books):
    exact = books[books['Book-Title'].str.lower() == book_title.lower()]['ISBN'].values
    if len(exact) > 0:
        return exact
    partial = books[books['Book-Title'].str.lower().str.startswith(
        book_title.lower()
    )]['ISBN'].values
    if len(partial) > 0:
        return partial
    return books[books['Book-Title'].str.contains(
        book_title, case=False, na=False
    )]['ISBN'].values

def recommend_user_overlap(book_title, ratings, books, min_rating=7, n=10):
    matching = find_book_isbn(book_title, books)
    if len(matching) == 0:
        return None, "Book not found in dataset.", None

    fans = ratings[
        (ratings['ISBN'].isin(matching)) &
        (ratings['Book-Rating'] >= min_rating)
    ]['User-ID'].unique()

    if len(fans) == 0:
        # fallback — try any rating
        fans = ratings[
            (ratings['ISBN'].isin(matching)) &
            (ratings['Book-Rating'] > 0)
        ]['User-ID'].unique()

    if len(fans) == 0:
        return None, "No users found who rated this book.", None

    fan_ratings = ratings[
        (ratings['User-ID'].isin(fans)) &
        (~ratings['ISBN'].isin(matching)) &
        (ratings['Book-Rating'] > 0)
    ]

    if len(fan_ratings) == 0:
        return None, "Not enough overlap data.", None

    book_scores = fan_ratings.groupby('ISBN').agg(
        fan_count=('User-ID', 'count'),
        avg_rating=('Book-Rating', 'mean')
    ).reset_index()

    book_scores['score'] = book_scores['fan_count'] * book_scores['avg_rating']
    dynamic_min = max(1, min(2, int(len(fans) * 0.01)))
    book_scores = book_scores[book_scores['fan_count'] >= dynamic_min]

    if len(book_scores) == 0:
        return None, "Not enough overlap data.", None

    top_books = book_scores.sort_values('score', ascending=False).head(n)

    result = books[books['ISBN'].isin(top_books['ISBN'])][
        ['ISBN', 'Book-Title', 'Book-Author', 'Image-URL-M']
    ].copy()
    result = result.set_index('ISBN')
    result['score'] = top_books.set_index('ISBN')['score']
    result['fan_count'] = top_books.set_index('ISBN')['fan_count']

    return result.sort_values('score', ascending=False), None, len(fans)

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("📚 Book Recommender")
st.markdown("Enter a book title and get personalised recommendations based on reader behaviour.")
st.markdown("*Powered by User-Overlap collaborative filtering*")

# Load data with spinner
with st.spinner("Loading data..."):
    ratings, books = load_data()
    gc.collect()

st.success(f"Ready! {len(ratings):,} ratings loaded.")

# Controls
book_input = st.text_input(
    "Enter a book title:",
    placeholder="e.g. The Da Vinci Code, Harry Potter, The Hobbit"
)

col1, col2 = st.columns(2)
with col1:
    n_recommendations = st.slider(
        "Number of recommendations:",
        min_value=5, max_value=20, value=10
    )
with col2:
    min_rating = st.slider(
        "Minimum rating to count as 'liked':",
        min_value=5, max_value=10, value=7
    )

# Search
if st.button("Find recommendations", type="primary") or book_input:
    if book_input.strip() == "":
        st.warning("Please enter a book title.")
    else:
        with st.spinner("Finding recommendations..."):
            result, error, fan_count = recommend_user_overlap(
                book_input, ratings, books,
                min_rating=min_rating,
                n=n_recommendations
            )

        if result is None:
            st.error(error)
        else:
            st.info(f"👥 Found **{fan_count}** readers who liked this book (rated ≥{min_rating})")
            st.caption("Recommendations based on books also loved by readers who enjoyed your book.")
            st.markdown("---")
            st.markdown("### Recommended books:")

            for i, (isbn, row) in enumerate(result.iterrows()):
                col1, col2 = st.columns([1, 4])
                with col1:
                    if pd.notna(row.get('Image-URL-M')) and row.get('Image-URL-M') != '':
                        st.image(row['Image-URL-M'], width=80)
                    else:
                        st.markdown("📖")
                with col2:
                    st.markdown(f"**{i+1}. {row['Book-Title']}**")
                    st.markdown(f"*{row['Book-Author']}*")
                    st.markdown(f"Score: `{row['score']:.1f}` | Liked by `{int(row['fan_count'])}` fans")
                st.markdown("---")
