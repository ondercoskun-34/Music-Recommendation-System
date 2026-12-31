# 🎧 Groove | Music Recommendation System

A hybrid music recommendation system that combines audio similarity and track popularity to recommend five songs based on a selected track.

## 📸 Application Preview

![Groove Music Recommendation System](app.png)

## 📊 Dataset

- **26,229** unique song–artist pairs
- **11** audio features
- **5** recommendations per selection

[Spotify Music Dataset](https://github.com/rfordatascience/tidytuesday/blob/main/data/2020/2020-01-21/readme.md)

## ⚙️ Recommendation Approach

Audio features are normalized using MinMaxScaler, and musical similarity is calculated using Cosine Similarity.

| Component | Weight |
|-----------|--------|
| Audio Similarity | 80% |
| Track Popularity | 20% |

## 🚀 Features

- Song and artist search
- Hybrid music recommendations
- Individual recommendation scores
- Direct Spotify links
- Interactive Streamlit interface

## 🛠️ Technologies

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Streamlit

## 💻 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py