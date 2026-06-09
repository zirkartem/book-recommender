import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
import streamlit as st

# ── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Book Recommender",
    page_icon="📚",
    layout="centered"
)

# ── LOAD & PROCESS DATA ───────────────────────────────────────────────────────
@st.cache_data
def load_data():
    ratings = pd.read_csv('Ratings.csv', encoding='latin-1', low_memory=False)
    books = pd.read_csv('Books_filtered.csv.gz', encoding='utf-8', compression='gzip', low_memory=False)
    return ratings, books

@st.cache_data
def build_svd_model(n_factors=20):
    ratings, books = load_data()

    user_counts = ratings['User-ID'].value_counts()
    book_counts = ratings['ISBN'].value_counts()
    active_users = user_counts[user_counts >= 5].index
    popular_books = book_counts[book_counts >= 10].index

    filtered = ratings[
        ratings['User-ID'].isin(active_users) &
        ratings['ISBN'].isin(popular_books)
    ]

    book_user_matrix = filtered.pivot_table(
        index='ISBN',
        columns='User-ID',
        values='Book-Rating'
    ).fillna(0)

    sparse_matrix = csr_matrix(book_user_matrix.values)
    k = min(n_factors, min(sparse_matrix.shape) - 1)
    U, sigma, Vt = svds(sparse_matrix, k=k)
    U = U[:, ::-1]
    sigma = sigma[::-1]
    Vt = Vt[::-1, :]
    approximated = U @ np.diag(sigma) @ Vt

    approx_df = pd.DataFrame(
        approximated,
        index=book_user_matrix.index,
        columns=book_user_matrix.columns
    )

    matrix = approx_df.values
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normalized = matrix / norms
    sim_matrix = normalized @ normalized.T

    similarity_df = pd.DataFrame(
        sim_matrix,
        index=book_user_matrix.index,
        columns=book_user_matrix.index
    )

    return similarity_df, filtered, ratings, books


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


def recommend_svd(book_title, similarity_df, ratings, books, n=10):
    matching = find_book_isbn(book_title, books)
    if len(matching) == 0:
        return None, "Book not found in dataset.", None, None

    matching_in_matrix = [isbn for isbn in matching if isbn in similarity_df.index]
    if not matching_in_matrix:
        return None, "Not enough ratings for this book.", None, None

    rating_counts = {isbn: ratings[ratings['ISBN'] == isbn].shape[0]
                     for isbn in matching_in_matrix}
    isbn = max(rating_counts, key=rating_counts.get)
    edition_title = books[books['ISBN'] == isbn]['Book-Title'].values[0]
    total_ratings = rating_counts[isbn]

    same_book_isbns = set(matching)
    similar = similarity_df[isbn].sort_values(ascending=False)
    similar = similar[~similar.index.isin(same_book_isbns)][1:n+1]

    result = books[books['ISBN'].isin(similar.index)][
        ['ISBN', 'Book-Title', 'Book-Author', 'Image-URL-M']
    ].copy()
    result = result.set_index('ISBN')
    result['score'] = similar
    result['score_label'] = 'Similarity'
    return result.sort_values('score', ascending=False), edition_title, total_ratings, None


def recommend_user_overlap(book_title, ratings, books, min_rating=7, min_fans=2, n=10):
    matching = find_book_isbn(book_title, books)
    if len(matching) == 0:
        return None, "Book not found in dataset.", None, None

    fans = ratings[
        (ratings['ISBN'].isin(matching)) &
        (ratings['Book-Rating'] >= min_rating)
    ]['User-ID'].unique()

    if len(fans) == 0:
        return None, "No users found who rated this book highly.", None, None

    fan_ratings = ratings[
        (ratings['User-ID'].isin(fans)) &
        (~ratings['ISBN'].isin(matching)) &
        (ratings['Book-Rating'] >= min_rating)
    ]

    if len(fan_ratings) == 0:
        return None, "Not enough overlap data.", None, None

    book_scores = fan_ratings.groupby('ISBN').agg(
        fan_count=('User-ID', 'count'),
        avg_rating=('Book-Rating', 'mean')
    ).reset_index()

    book_scores['score'] = book_scores['fan_count'] * book_scores['avg_rating']
    book_scores = book_scores[book_scores['fan_count'] >= min_fans]

    if len(book_scores) == 0:
        return None, "Not enough overlap data.", None, None

    top_books = book_scores.sort_values('score', ascending=False).head(n)

    result = books[books['ISBN'].isin(top_books['ISBN'])][
        ['ISBN', 'Book-Title', 'Book-Author', 'Image-URL-M']
    ].copy()
    result = result.set_index('ISBN')
    result['score'] = top_books.set_index('ISBN')['score']
    result['fan_count'] = top_books.set_index('ISBN')['fan_count']
    result['score_label'] = 'Score'
    return result.sort_values('score', ascending=False), None, None, len(fans)


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("📚 Book Recommender")
st.markdown("Enter a book title and get personalised recommendations based on reader behaviour.")

# Load model
with st.spinner("Loading data and building SVD model... (first run takes ~30 seconds)"):
    similarity_df, filtered, ratings, books = build_svd_model(n_factors=20)

st.success("Model ready!")

# Controls
book_input = st.text_input(
    "Enter a book title:",
    placeholder="e.g. The Da Vinci Code, Harry Potter, The Hobbit"
)

col1, col2 = st.columns(2)
with col1:
    n_recommendations = st.slider(
        "Number of recommendations:", min_value=5, max_value=20, value=10
    )
with col2:
    method = st.selectbox(
        "Recommendation method:",
        options=["User Overlap", "SVD (Matrix Factorization)"],
        help="User Overlap: finds books liked by readers who also liked your book. SVD: uses matrix factorization to find similar books."
    )

# Extra controls for user overlap
if method == "User Overlap":
    min_rating = st.slider(
        "Minimum rating to count as 'liked':",
        min_value=5, max_value=10, value=7,
        help="Only users who rated the book at least this highly are considered fans"
    )
else:
    min_rating = 7

# Search
if st.button("Find recommendations", type="primary") or book_input:
    if book_input.strip() == "":
        st.warning("Please enter a book title.")
    else:
        with st.spinner("Finding recommendations..."):
            if method == "SVD (Matrix Factorization)":
                result, edition_title, total_ratings, fan_count = recommend_svd(
                    book_input, similarity_df, ratings, books, n=n_recommendations
                )
            else:
                result, edition_title, total_ratings, fan_count = recommend_user_overlap(
                    book_input, ratings, books,
                    min_rating=min_rating,
                    n=n_recommendations
                )

        if result is None:
            st.error(edition_title)
        else:
            # Info banner
            if method == "SVD (Matrix Factorization)" and edition_title:
                st.info(f"📖 Using edition: **{edition_title}** ({total_ratings} total ratings)")
            elif method == "User Overlap" and fan_count is not None:
                st.info(f"👥 Found **{fan_count}** readers who liked this book highly (rated ≥{min_rating})")

            # Method explanation
            if method == "SVD (Matrix Factorization)":
                st.caption("SVD decomposes the rating matrix into latent factors to find books with similar rating patterns.")
            else:
                st.caption("User Overlap finds books that were also highly rated by readers who loved your book.")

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
                    score_label = row.get('score_label', 'Score')
                    st.markdown(f"{score_label}: `{row['score']:.2f}`")
                    if 'fan_count' in row and pd.notna(row['fan_count']):
                        st.markdown(f"Liked by `{int(row['fan_count'])}` fans")
                st.markdown("---")