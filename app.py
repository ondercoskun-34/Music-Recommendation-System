import streamlit as st
import pandas as pd
import numpy as np
import pickle
from html import escape
from sklearn.metrics.pairwise import cosine_similarity

# Sayfa ayarları
st.set_page_config(
    page_title="Groove | Music Recommendation",
    page_icon="🎧",
    layout="wide"
)

# Modeli yükle
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)

model = load_model()

music = model["music"].reset_index(drop=True)
x2 = model["x2"]

# Sayfa tasarımı
st.markdown("""
<style>

.stApp {
    background:
    radial-gradient(ellipse at top right, #123c32, transparent 50%),
    linear-gradient(145deg, #090d12, #10191e);
    color: white;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1050px;
    padding-top: 60px;
    padding-bottom: 30px;
}

.hero {
    background: linear-gradient(115deg, #10392e, #126044, #168657);
    border: 1px solid #297e60;
    border-radius: 26px;
    padding: 45px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 15px 40px rgba(0,0,0,0.30);
}

.hero-title {
    font-size: clamp(34px, 5vw, 56px);
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -2px;
    line-height: 1.15;
    margin-bottom: 14px;
    position: relative;
    z-index: 2;
}

.hero-text {
    font-size: 17px;
    color: #d5f5e5;
    position: relative;
    z-index: 2;
}

.hero-label {
    color: #90ffc4;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 3px;
    margin-bottom: 18px;
}

.record {
    position: absolute;
    right: -25px;
    top: -45px;
    width: 340px;
    height: 340px;
    border-radius: 50%;
    background:
        radial-gradient(circle,
        #101010 3%,
        #1ed760 3.5%,
        #159947 17%,
        transparent 17.5%),
        repeating-radial-gradient(
        #101415 0px,
        #262c2c 2px,
        #101415 4px);
    box-shadow: -15px 15px 35px #00000060;
}

.brand {
    font-size: 30px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 24px;
    letter-spacing: -1px;
}

.brand span {
    color: #1ed760;
}

.section-title {
    font-size: 24px;
    color: #ffffff;
    font-weight: 700;
    margin-bottom: 8px;
}

.description {
    color: #afc3c1;
    font-size: 15px;
    margin-bottom: 20px;
}

.stats {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin-bottom: 28px;
}

.stat-card {
    background: #151f25;
    border: 1px solid #2a393e;
    border-radius: 18px;
    padding: 20px;
    text-align: center;
}

.stat-number {
    font-size: 28px;
    font-weight: 750;
    color: #54e894;
}

.stat-label {
    font-size: 14px;
    color: #b6c7ce;
    margin-top: 5px;
}

div[data-baseweb="select"] > div {
    background-color: #f5faf8 !important;
    border: 2px solid #44d98b !important;
    border-radius: 13px !important;
    min-height: 55px !important;
}

div[data-baseweb="select"] * {
    color: #10241c !important;
    -webkit-text-fill-color: #10241c !important;
}

div[data-baseweb="select"] input {
    font-size: 16px !important;
}

div.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #1ed760, #35e79a);
    color: #061b10 !important;
    border: none !important;
    border-radius: 14px;
    min-height: 55px;
    font-size: 17px;
    font-weight: 750;
    transition: all 0.25s ease;
    box-shadow: 0 6px 20px rgba(30,215,96,0.18);
}

div.stButton > button p {
    color: #061b10 !important;
    font-size: 17px;
    font-weight: 750;
}

div.stButton > button:hover {
    background: #75ffb0 !important;
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(30,215,96,0.35);
}

.selected-song {
    background: #113326;
    border-left: 5px solid #1ed760;
    border-radius: 14px;
    padding: 20px;
    margin: 24px 0;
}

.selected-label {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    color: #58e997;
}

.selected-name {
    font-size: 22px;
    font-weight: 700;
    color: white;
    margin-top: 6px;
    overflow-wrap: anywhere;
}

.song-card {
    display: flex;
    align-items: center;
    gap: 18px;
    background: linear-gradient(110deg, #172329, #14201f);
    border: 1px solid #2b3d40;
    border-radius: 18px;
    margin-bottom: 14px;
    padding: 20px;
    transition: all 0.25s ease;
}

.song-card:hover {
    border-color: #1ed760;
    background: #1a322b;
    transform: translateY(-2px);
}

.rank {
    display: flex;
    align-items: center;
    justify-content: center;
    background: #204638;
    color: #65f5a2;
    border-radius: 14px;
    min-width: 52px;
    height: 52px;
    font-size: 19px;
    font-weight: 750;
}

.song-info {
    flex: 1;
    min-width: 0;
}

.song-title {
    font-size: 18px;
    font-weight: 700;
    color: #ffffff;
    overflow-wrap: anywhere;
}

.artist {
    font-size: 15px;
    color: #b1c2ca;
    margin-top: 5px;
}

.score {
    color: #54e894;
    font-size: 19px;
    font-weight: 750;
    text-align: center;
}

.score-label {
    font-size: 12px;
    color: #b6c7ce;
    font-weight: 400;
    margin-top: 4px;
}

.spotify-link {
    display: inline-block;
    background: #1ed760;
    color: #061b10 !important;
    text-decoration: none !important;
    padding: 12px 20px;
    border-radius: 30px;
    font-size: 14px;
    font-weight: 750;
    white-space: nowrap;
    text-align: center;
    transition: all 0.2s ease;
}

.spotify-link:hover {
    background: #75ffb0;
}

.footer {
    border-top: 1px solid #29383e;
    padding-top: 25px;
    margin-top: 45px;
    text-align: center;
    color: #9eb0ba;
    font-size: 14px;
}

.footer-name {
    color: #58e997;
    font-size: 17px;
    font-weight: 700;
    margin-top: 6px;
}

@media (max-width: 700px) {

    .hero {
        padding: 28px 20px;
    }

    .record {
        opacity: 0.25;
        right: -150px;
    }

    .stats {
        gap: 8px;
    }

    .stat-card {
        padding: 14px 5px;
    }

    .stat-number {
        font-size: 21px;
    }

    .stat-label {
        font-size: 12px;
    }

    .song-card {
        flex-wrap: wrap;
        padding: 15px;
    }

    .song-info {
        min-width: 60%;
    }

    .spotify-link {
        flex: 1;
    }

}

</style>
""", unsafe_allow_html=True)


# Hibrit öneri fonksiyonu
def hybrid_recommend(index):

    similarity = cosine_similarity(
        x2[index:index+1], x2
    )[0]

    popularity = music["track_popularity"] / 100

    hybrid_score = similarity * 0.8 + popularity * 0.2

    hybrid_score = hybrid_score.drop(index)

    result = hybrid_score.nlargest(5).index

    recommendations = music.loc[result].copy()

    recommendations["hybrid_score"] = hybrid_score.loc[result]

    return recommendations


# Uygulama logosu
st.markdown("""
<div class="brand">
    <span>♫</span> Groove<span>.</span>
</div>
""", unsafe_allow_html=True)


# Ana başlık
st.markdown("""
<div class="hero">
    <div class="record"></div>
    <div class="hero-label">MUSIC DISCOVERY</div>
    <div class="hero-title">
        Find your next<br>favorite song.
    </div>
    <div class="hero-text">
        Discover music that matches your sound.
    </div>
</div>
""", unsafe_allow_html=True)


# Bilgi kartları
st.html(f"""
<div class="stats">
    <div class="stat-card">
        <div class="stat-number">{len(music):,}</div>
        <div class="stat-label">Available Tracks</div>
    </div>
    <div class="stat-card">
        <div class="stat-number">{x2.shape[1]}</div>
        <div class="stat-label">Audio Features</div>
    </div>
    <div class="stat-card">
        <div class="stat-number">5</div>
        <div class="stat-label">Recommendations</div>
    </div>
</div>
""")


# Şarkı seçim alanı
st.markdown("""
<div class="section-title">Discover Music</div>
<div class="description">
    Search for a song or artist to get personalized recommendations.
</div>
""", unsafe_allow_html=True)


# Şarkı ve sanatçı isimlerini birleştir
song_list = (
    music["track_name"] + " — " + music["track_artist"]
).tolist()


# Şarkı seçim kutusu
selected_index = st.selectbox(
    "Search for a song or artist",
    options=range(len(song_list)),
    format_func=lambda i: song_list[i],
    index=None,
    placeholder="Search for a song or artist...",
    label_visibility="collapsed"
)


# Öneri butonu
if st.button("♫   Get Recommendations", width="stretch"):

    if selected_index is None:

        st.warning("Please select a song first.")

    else:

        selected_song = music.iloc[selected_index]

        recommendations = hybrid_recommend(selected_index)

        # Seçilen şarkıyı göster
        st.html(f"""
        <div class="selected-song">
            <div class="selected-label">SELECTED TRACK</div>
            <div class="selected-name">
                {escape(str(selected_song['track_name']))}
            </div>
            <div class="artist">
                {escape(str(selected_song['track_artist']))}
            </div>
        </div>
        """)

        # Sonuç başlığı
        st.markdown("""
        <div class="section-title">
            Recommended for You
        </div>
        <div class="description">
            Five tracks selected using audio similarity and popularity.
        </div>
        """, unsafe_allow_html=True)

        # Öneri kartlarını oluştur
        for rank, (_, row) in enumerate(
            recommendations.iterrows(), start=1
        ):

            song_name = escape(str(row["track_name"]))
            artist_name = escape(str(row["track_artist"]))
            score = row["hybrid_score"]

            spotify_url = (
                f"https://open.spotify.com/track/{row['track_id']}"
            )

            st.html(f"""
            <div class="song-card">

                <div class="rank">{rank:02d}</div>

                <div class="song-info">
                    <div class="song-title">{song_name}</div>
                    <div class="artist">{artist_name}</div>
                </div>

                <div class="score">
                    {score:.4f}
                    <div class="score-label">Hybrid Score</div>
                </div>

                <a class="spotify-link"
                   href="{spotify_url}"
                   target="_blank"
                   rel="noopener noreferrer">
                   Open in Spotify ↗
                </a>

            </div>
            """)


# Alt bilgi
st.markdown("""
<div class="footer">
    Hybrid Music Recommendation System
    <br><br>
    Data Scientist
    <div class="footer-name">Önder Coşkun</div>
</div>
""", unsafe_allow_html=True)