import os
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go

# Always resolve paths relative to this file
os.chdir(os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="Spotify Mood Classifier", page_icon="🎵", layout="wide")

# ── Load models ────────────────────────────────────────────────
@st.cache_resource
def load_models():
    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("models/rf_model.pkl", "rb") as f:
        rf = pickle.load(f)
    with open("models/knn.pkl", "rb") as f:
        knn = pickle.load(f)
    with open("models/mood_map.pkl", "rb") as f:
        mood_map = pickle.load(f)
    return scaler, rf, knn, mood_map

@st.cache_data
def load_data():
    return pd.read_parquet("data/tracks_labelled.parquet")

scaler, rf, knn, mood_map = load_models()
df = load_data()

AUDIO_FEATURES = ["valence", "energy", "danceability",
                  "tempo", "acousticness", "loudness", "speechiness"]

MOOD_EMOJI  = {"Happy": "😊", "Energetic": "⚡", "Calm": "🌿",
               "Melancholic": "🌧️", "Intense": "🔥"}
MOOD_COLORS = {"Happy": "#FFD700", "Energetic": "#FF6B35", "Calm": "#4ECDC4",
               "Melancholic": "#6C7A89", "Intense": "#E74C3C"}

# ── Sidebar ────────────────────────────────────────────────────
st.sidebar.title("🎵 Spotify Mood AI")
page = st.sidebar.radio("Navigate",
       ["Mood Predictor", "Decade Trends", "Model Metrics"])

# ══════════════════════════════════════════════════════════════
#  PAGE 1 — MOOD PREDICTOR
# ══════════════════════════════════════════════════════════════
if page == "Mood Predictor":
    st.title("🔮 Mood Predictor")
    st.markdown("Adjust the audio features and get an instant mood prediction + 5 similar tracks.")

    col_sliders, col_result = st.columns([1, 1], gap="large")

    with col_sliders:
        st.markdown("### 🎚️ Audio Features")
        valence      = st.slider("Valence (positivity)",  0.0, 1.0, 0.5, 0.01,
                                  help="0 = sad/dark, 1 = happy/euphoric")
        energy       = st.slider("Energy",                0.0, 1.0, 0.5, 0.01,
                                  help="0 = calm, 1 = intense")
        danceability = st.slider("Danceability",          0.0, 1.0, 0.5, 0.01)
        tempo        = st.slider("Tempo (BPM)",           40.0, 220.0, 120.0, 1.0)
        acousticness = st.slider("Acousticness",          0.0, 1.0, 0.5, 0.01,
                                  help="0 = electronic, 1 = acoustic")
        loudness     = st.slider("Loudness (dB)",        -60.0, 5.0, -10.0, 0.1)
        speechiness  = st.slider("Speechiness",           0.0, 1.0, 0.05, 0.01)
        predict_btn  = st.button("🎯 Predict Mood", type="primary",
                                  use_container_width=True)

    with col_result:
        if predict_btn:
            X_input        = np.array([[valence, energy, danceability, tempo,
                                        acousticness, loudness, speechiness]])
            X_scaled_input = scaler.transform(X_input)
            mood           = rf.predict(X_scaled_input)[0]
            proba          = rf.predict_proba(X_scaled_input)[0]
            proba_dict     = dict(zip(rf.classes_, proba))
            emoji          = MOOD_EMOJI[mood]
            color          = MOOD_COLORS[mood]

            st.markdown(f"""
<div style="background:{color}22;border:2px solid {color};
     border-radius:16px;padding:24px;text-align:center;margin-bottom:20px">
  <div style="font-size:3rem">{emoji}</div>
  <div style="font-size:2rem;font-weight:700;color:{color}">{mood}</div>
</div>""", unsafe_allow_html=True)

            st.markdown("#### Confidence")
            for m, p in sorted(proba_dict.items(), key=lambda x: -x[1]):
                st.markdown(f"{MOOD_EMOJI[m]} **{m}** `{p*100:.1f}%`")
                st.progress(float(p))

            st.markdown("#### 🎶 5 Similar Tracks")
            distances, indices = knn.kneighbors(X_scaled_input)
            for dist, idx in zip(distances[0][:5], indices[0][:5]):
                row      = df.iloc[idx]
                rec_mood = row.get("mood", "")
                rc       = MOOD_COLORS.get(rec_mood, "#888")
                name     = row.get("name", "—")
                artists  = row.get("artists", "—")
                year     = int(row.get("year", 0))
                st.markdown(f"""
<div style="border-left:4px solid {rc};border-radius:8px;
     padding:10px 14px;margin:6px 0;background:#1e1e1e">
  <b>{name}</b><br>
  <span style="color:#aaa">{artists} · {year}</span>
  <span style="float:right;color:{rc}">{MOOD_EMOJI.get(rec_mood,"")} {rec_mood}</span>
</div>""", unsafe_allow_html=True)
        else:
            st.info("👈 Adjust the sliders and click **Predict Mood**")

# ══════════════════════════════════════════════════════════════
#  PAGE 2 — DECADE TRENDS
# ══════════════════════════════════════════════════════════════
elif page == "Decade Trends":
    st.title("📊 How Music Evolved (1960–2020)")
    st.markdown("A data-backed story of how the emotional fingerprint of music shifted over 60 years.")

    decade_avg = df.groupby("decade")[AUDIO_FEATURES].mean()

    # Headline metrics
    st.markdown("### Key Shifts (1960 → 2020)")
    cols = st.columns(4)
    for col, (label, feat) in zip(cols, [
        ("⚡ Energy",       "energy"),
        ("🎸 Acousticness", "acousticness"),
        ("💃 Danceability", "danceability"),
        ("😊 Valence",      "valence")
    ]):
        v1  = decade_avg.loc[1960, feat]
        v2  = decade_avg.loc[2020, feat]
        pct = (v2 - v1) / v1 * 100
        col.metric(label, f"{pct:+.1f}%", "1960 → 2020")

    st.divider()

    # Feature trend lines
    st.markdown("### Feature Trends by Decade")
    feat_choice = st.multiselect(
        "Select features to plot", AUDIO_FEATURES,
        default=["energy", "acousticness", "valence", "danceability"]
    )

    if feat_choice:
        palette = ["#FF6B35", "#4ECDC4", "#FFD700", "#E74C3C",
                   "#58a6ff", "#6C7A89", "#a29bfe"]
        fig = go.Figure()
        for i, feat in enumerate(feat_choice):
            fig.add_trace(go.Scatter(
                x=decade_avg.index,
                y=decade_avg[feat],
                name=feat.capitalize(),
                mode="lines+markers",
                line=dict(color=palette[i % len(palette)], width=2.5),
                marker=dict(size=8)
            ))
        fig.update_layout(
            xaxis_title="Decade",
            yaxis_title="Mean Value",
            height=420,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=-0.2)
        )
        st.plotly_chart(fig, use_container_width=True)

    # Mood distribution by decade
    st.markdown("### Mood Distribution by Decade")
    mood_dist = df.groupby(["decade", "mood"]).size().reset_index(name="count")
    total     = df.groupby("decade").size().reset_index(name="total")
    mood_dist = mood_dist.merge(total, on="decade")
    mood_dist["pct"] = (mood_dist["count"] / mood_dist["total"] * 100).round(1)

    fig2 = px.bar(
        mood_dist, x="decade", y="pct", color="mood",
        color_discrete_map=MOOD_COLORS, barmode="stack",
        labels={"pct": "% of Tracks", "decade": "Decade", "mood": "Mood"}
    )
    fig2.update_layout(
        height=400,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Track count per decade
    st.markdown("### Track Volume by Decade")
    decade_counts = df.groupby("decade").size().reset_index(name="count")
    fig3 = px.bar(
        decade_counts, x="decade", y="count",
        color_discrete_sequence=["#1DB954"],
        labels={"count": "Number of Tracks", "decade": "Decade"}
    )
    fig3.update_layout(
        height=320,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig3, use_container_width=True)

# ══════════════════════════════════════════════════════════════
#  PAGE 3 — MODEL METRICS
# ══════════════════════════════════════════════════════════════
elif page == "Model Metrics":
    st.title("🤖 Model Performance")

    c1, c2, c3 = st.columns(3)
    c1.metric("Random Forest Accuracy", "97.04%")
    c2.metric("Silhouette Score (k=5)", "0.186")
    c3.metric("Tracks Clustered",       "409,715")

    st.divider()

    # Feature importances
    st.markdown("### What Drives Mood? — Feature Importances")
    fi = pd.Series(rf.feature_importances_,
                   index=AUDIO_FEATURES).sort_values()
    fig_fi = px.bar(
        x=fi.values, y=fi.index,
        orientation="h",
        color=fi.values,
        color_continuous_scale="Viridis",
        labels={"x": "Importance Score", "y": "Feature"}
    )
    fig_fi.update_layout(
        height=340,
        coloraxis_showscale=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )
    st.plotly_chart(fig_fi, use_container_width=True)

    # Mood cluster sizes
    st.markdown("### Mood Cluster Sizes")
    mc = df["mood"].value_counts().reset_index()
    mc.columns = ["mood", "count"]
    fig_pie = px.pie(
        mc, names="mood", values="count",
        color="mood", color_discrete_map=MOOD_COLORS,
        hole=0.4
    )
    fig_pie.update_layout(height=400)
    st.plotly_chart(fig_pie, use_container_width=True)

    # Mood summary table
    st.markdown("### Cluster Summary")
    summary = []
    for mood in ["Happy", "Energetic", "Calm", "Melancholic", "Intense"]:
        count = (df["mood"] == mood).sum()
        pct   = count / len(df) * 100
        summary.append({
            "Mood":   f"{MOOD_EMOJI[mood]} {mood}",
            "Tracks": f"{count:,}",
            "Share":  f"{pct:.1f}%"
        })
    st.table(pd.DataFrame(summary))