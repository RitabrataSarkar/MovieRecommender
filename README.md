<div align="center">
  
# 🎬 Deep Learning Movie Recommender

[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-%23FE4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)](https://www.python.org/)

*A powerful, interactive Movie Recommendation System powered by a Stacked AutoEncoder Neural Network.*

</div>

---

## ✨ Features

- **🧠 Deep Learning Engine**: Built with a PyTorch Stacked AutoEncoder (SAE) to capture complex, non-linear user-item interactions from sparse datasets.
- **⚡ Live Training**: Watch the Neural Network learn in real-time! The training progress and RMSE loss curve are dynamically plotted as epochs complete.
- **🎯 Interactive UI**: A sleek, unified Streamlit web application allows you to search and rate movies effortlessly.
- **🔮 Instant Predictions**: Get personalized top-N movie recommendations instantly after rating just 5 movies.
- **📊 Masked Evaluation**: Uses a custom MSE loss function that elegantly masks unrated items, calculating performance strictly on known data.

## 🛠️ Architecture

```mermaid
graph TD;
    A[User Ratings] --> B[Input Layer 1682 nodes];
    B --> C[Hidden Layer 1: 20 nodes];
    C --> D[Hidden Layer 2: 10 nodes];
    D --> E[Hidden Layer 3: 20 nodes];
    E --> F[Output Layer 1682 nodes];
    F --> G[Predicted Ratings];
```

The model architecture consists of symmetrical fully connected layers with Sigmoid activations, designed to encode user preferences into a compressed latent space and decode them to predict missing ratings.

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed.

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/RitabrataSarkar/MovieRecommender.git
   cd MovieRecommender
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install the dependencies:**
   ```bash
   pip install streamlit torch numpy pandas
   ```
   *(Note: For PyTorch on CPU, you might need: `pip install torch --index-url https://download.pytorch.org/whl/cpu`)*

### Running the App

Start the Streamlit server:
```bash
streamlit run app.py
```
Open your browser to `http://localhost:8501`.

## 🎮 How to Use

1. **Configure & Train**: Open the sidebar to adjust `Epochs`, `Learning Rate`, and `Weight Decay`. Click **Train Model**.
2. **Rate Movies**: In the main interface, search for movies and use the slider to rate them (1-5 stars). Rate at least 5 movies to give the model a sense of your taste.
3. **Get Recommendations**: Click the **Get Recommendations** button to let the trained AutoEncoder predict and rank your top movie matches!

## 📂 Dataset

This project uses the famous **[MovieLens 100K Dataset](https://grouplens.org/datasets/movielens/100k/)** collected by the GroupLens Research Project at the University of Minnesota.

---
*Built with ❤️ for Machine Learning enthusiasts.*
