import streamlit as st
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

# ---------------------------------------------------------------------------
# Data loading (Cached)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    genre_names = [
        "unknown", "Action", "Adventure", "Animation", "Children's",
        "Comedy", "Crime", "Documentary", "Drama", "Fantasy",
        "Film-Noir", "Horror", "Musical", "Mystery", "Romance",
        "Sci-Fi", "Thriller", "War", "Western",
    ]
    items = pd.read_csv(
        "ml-100k/u.item", sep="|", header=None, encoding="latin-1",
        names=["id", "title", "release_date", "video_release", "url"] + genre_names,
    )
    items["year"] = items["title"].str.extract(r"\((\d{4})\)")
    items["genres"] = items[genre_names].apply(
        lambda row: [g for g, v in zip(genre_names, row) if v == 1], axis=1
    )
    movies_df = items[["id", "title", "year", "genres"]].copy()

    train_raw = pd.read_csv("ml-100k/u1.base", delimiter="\t", header=None, names=["user", "movie", "rating", "timestamp"]).to_numpy()
    test_raw = pd.read_csv("ml-100k/u1.test", delimiter="\t", header=None, names=["user", "movie", "rating", "timestamp"]).to_numpy()

    nb_users = int(max(train_raw[:, 0].max(), test_raw[:, 0].max()))
    nb_movies = int(max(train_raw[:, 1].max(), test_raw[:, 1].max()))

    def convert(data):
        new_data = []
        for uid in range(1, nb_users + 1):
            user_mask = data[:, 0] == uid
            movie_ids = data[:, 1][user_mask]
            ratings = np.zeros(nb_movies)
            ratings[movie_ids - 1] = data[:, 2][user_mask]
            new_data.append(ratings.tolist())
        return new_data

    training_set = torch.FloatTensor(convert(train_raw))
    test_set = torch.FloatTensor(convert(test_raw))
    return training_set, test_set, nb_users, nb_movies, movies_df

training_set, test_set, nb_users, nb_movies, movies_df = load_data()

# ---------------------------------------------------------------------------
# SAE model definition
# ---------------------------------------------------------------------------
class SAE(nn.Module):
    def __init__(self, n_features):
        super(SAE, self).__init__()
        self.fc1 = nn.Linear(n_features, 20)
        self.fc2 = nn.Linear(20, 10)
        self.fc3 = nn.Linear(10, 20)
        self.fc4 = nn.Linear(20, n_features)
        self.activation = nn.Sigmoid()

    def forward(self, x):
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.activation(self.fc3(x))
        x = self.fc4(x)
        return x

@st.cache_resource
def get_model():
    return SAE(nb_movies)

sae = get_model()

# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("🎬 Stacked AutoEncoder Movie Recommender")

# Sidebar
st.sidebar.header("Training Configuration")
epochs = st.sidebar.slider("Epochs", 10, 500, 100, 10)
lr = st.sidebar.number_input("Learning Rate", 0.001, 0.1, 0.01, format="%0.3f")
wd = st.sidebar.number_input("Weight Decay", 0.0, 1.0, 0.5)

if st.sidebar.button("Train Model", type="primary"):
    st.session_state.is_trained = False
    criterion = nn.MSELoss()
    optimizer = optim.RMSprop(sae.parameters(), lr=lr, weight_decay=wd)
    
    st.subheader("Training Progress")
    progress_bar = st.progress(0)
    status_text = st.empty()
    chart_data = []
    chart = st.line_chart(chart_data)

    for epoch in range(1, epochs + 1):
        train_loss = 0.0
        s = 0.0
        for id_user in range(nb_users):
            inp = training_set[id_user].unsqueeze(0)
            target = inp.clone()
            if torch.sum(target.data > 0) > 0:
                output = sae(inp)
                target.requires_grad_(False)
                output[target == 0] = 0
                loss = criterion(output, target)
                mean_corrector = nb_movies / float(torch.sum(target.data > 0) + 1e-10)
                loss.backward()
                train_loss += np.sqrt(loss.item() * mean_corrector)
                s += 1.0
                optimizer.step()
                optimizer.zero_grad()
        
        epoch_loss = float(train_loss / s) if s > 0 else 0.0
        chart_data.append(epoch_loss)
        chart.line_chart(chart_data)
        progress_bar.progress(epoch / epochs)
        status_text.text(f"Epoch {epoch}/{epochs} | Train RMSE: {epoch_loss:.4f}")

    # Evaluate
    test_loss = 0.0
    s = 0.0
    with torch.no_grad():
        for id_user in range(nb_users):
            inp = training_set[id_user].unsqueeze(0)
            target = test_set[id_user].unsqueeze(0)
            if torch.sum(target.data > 0) > 0:
                output = sae(inp)
                output[target == 0] = 0
                loss = criterion(output, target)
                mean_corrector = nb_movies / float(torch.sum(target.data > 0) + 1e-10)
                test_loss += np.sqrt(loss.item() * mean_corrector)
                s += 1.0
    final_test_loss = float(test_loss / s) if s > 0 else 0.0
    st.success(f"Training Complete! Test RMSE: {final_test_loss:.4f}")
    st.session_state.is_trained = True

# Main Area
if "user_ratings" not in st.session_state:
    st.session_state.user_ratings = {}

col1, col2 = st.columns(2)

with col1:
    st.subheader("⭐ Rate Movies")
    movie_options = movies_df['title'].tolist()
    selected_movie_str = st.selectbox("Search and select a movie", movie_options)
    selected_idx = movie_options.index(selected_movie_str)
    selected_movie_id = movies_df.iloc[selected_idx]['id']
    
    rating = st.slider("Rating", 1, 5, 3)
    
    if st.button("Rate"):
        st.session_state.user_ratings[selected_movie_id] = rating
        st.toast(f"Rated {selected_movie_str}: {rating} stars")

    st.write("---")
    st.markdown("**Your Ratings:**")
    if not st.session_state.user_ratings:
        st.info("No movies rated yet.")
    else:
        for mid, r in st.session_state.user_ratings.items():
            title = movies_df[movies_df['id'] == mid].iloc[0]['title']
            st.write(f"- {title}: {r} ⭐")
        if st.button("Clear Ratings"):
            st.session_state.user_ratings = {}
            st.rerun()

with col2:
    st.subheader("🎯 Recommendations")
    top_n = st.selectbox("Number of recommendations", [10, 20, 50], index=1)
    if st.button("Get Recommendations", type="primary"):
        if not st.session_state.get('is_trained', False):
            st.error("Please train the model first.")
        elif len(st.session_state.user_ratings) < 5:
            st.warning(f"Please rate at least 5 movies (Current: {len(st.session_state.user_ratings)}).")
        else:
            user_vector = np.zeros(nb_movies)
            rated_ids = set()
            for mid, r in st.session_state.user_ratings.items():
                if 1 <= mid <= nb_movies:
                    user_vector[mid - 1] = float(r)
                    rated_ids.add(mid)

            inp = torch.FloatTensor(user_vector).unsqueeze(0)
            with torch.no_grad():
                predicted = sae(inp).squeeze(0).numpy()

            recommendations = []
            for idx in range(nb_movies):
                movie_id = idx + 1
                if movie_id in rated_ids:
                    continue
                row = movies_df[movies_df["id"] == movie_id]
                if row.empty:
                    continue
                row = row.iloc[0]
                recommendations.append({
                    "title": row['title'],
                    "genres": ", ".join(row["genres"]),
                    "score": float(predicted[idx]),
                })
            
            recommendations.sort(key=lambda x: x["score"], reverse=True)
            recs = recommendations[:top_n]
            
            for i, rec in enumerate(recs):
                st.markdown(f"**{i+1}. {rec['title']}** (Score: {rec['score']:.2f})")
                st.caption(rec['genres'])
