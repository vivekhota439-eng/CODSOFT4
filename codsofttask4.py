import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Sample movie dataset
movies = pd.DataFrame({
    "title": [
        "The Matrix", "Inception", "Interstellar",
        "The Dark Knight", "Pulp Fiction", "Fight Club"
    ],
    "genres": [
        "Action Sci-Fi", "Action Sci-Fi Thriller", "Sci-Fi Drama",
        "Action Crime Thriller", "Crime Drama", "Drama Thriller"
    ]
})

# Step 1: Convert genres into vectors
tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(movies["genres"])

# Step 2: Compute similarity
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# Step 3: Recommend function
def recommend(title, cosine_sim=cosine_sim):
    idx = movies[movies["title"] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:4]  # Top 3 recommendations
    movie_indices = [i[0] for i in sim_scores]
    return movies["title"].iloc[movie_indices]

# Example: Recommend similar movies to "Inception"
print("Recommendations for Inception:")
print(recommend("Inception"))
