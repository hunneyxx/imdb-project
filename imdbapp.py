import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

st.title("🎬 IMDB Movie Explorer and Recommender")

# Load CSV
df = pd.read_csv("imdb.csv")

# Fill missing values
df['plot_synopsis'] = df['plot_synopsis'].fillna("")
df['plot_summary'] = df['plot_summary'].fillna("")
df['genre'] = df['genre'].fillna("Unknown")
df['rating'] = pd.to_numeric(df['rating'], errors='coerce').fillna(0)
df['duration'] = pd.to_numeric(df['duration'], errors='coerce').fillna(0)

# Create a title column from movie_id
df['title'] = "Movie " + df['movie_id'].astype(str)

# Extract year from release_date
df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
df['year'] = df['release_date'].dt.year.fillna(0).astype(int)

# Sidebar sort option
sort_option = st.sidebar.selectbox("📊 Sort movies by:", ['rating', 'duration', 'year'])
df_sorted = df.sort_values(by=sort_option, ascending=False)

# Show table
st.subheader(f"📋 Top Movies Sorted by {sort_option.capitalize()}")
st.dataframe(df_sorted[['title', 'genre', 'rating', 'duration', 'year']].reset_index(drop=True))

# Recommender system
st.subheader("🔍 Movie Recommender")
movie_titles = df['title'].tolist()
selected_movie = st.selectbox("Select a movie:", movie_titles)

if selected_movie:
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['plot_synopsis'])
    cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)
    
    idx = df[df['title'] == selected_movie].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_indices = [i[0] for i in sim_scores[1:6]]

    st.markdown("**Top 5 similar movies:**")
    for i in sim_indices:
        st.write(f"🎥 {df.iloc[i]['title']} — Genre: {df.iloc[i]['genre']} — Rating: {df.iloc[i]['rating']}")

# Genre distribution chart
st.subheader("📈 Genre Distribution")
genre_counts = df['genre'].value_counts().head(10)
fig, ax = plt.subplots()
genre_counts.plot(kind='bar', ax=ax)
ax.set_xlabel("Genre")
ax.set_ylabel("Number of Movies")
ax.set_title("Top 10 Genres")
st.pyplot(fig)
