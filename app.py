import pandas as pd
import streamlit as st
import random

# Page config (must be first)
st.set_page_config(page_title="Emotion Music App 🎧")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
data = pd.read_csv("data.csv")

X = data["text"]
y = data["emotion"]

# Text cleaning
def clean_text(text):
    return text.lower().strip()

# Convert text → numbers
vectorizer = TfidfVectorizer(stop_words='english')
X_vec = vectorizer.fit_transform(X)

# Train model
model = LogisticRegression()
model.fit(X_vec, y)

# Predict emotion
def predict_emotion(text):
    text = clean_text(text)
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    confidence = model.predict_proba(text_vec).max()
    return prediction, confidence

# Music dictionary
music = {
    "joy": [
        ("Shape of You", "https://www.youtube.com/watch?v=JGwWNGJdvx8"),
        ("Blinding Lights", "https://www.youtube.com/watch?v=4NRXx6U8ABQ"),
        ("Happy", "https://www.youtube.com/watch?v=ZbZSe6N_BXs")
    ],
    "sadness": [
        ("Someone Like You", "https://www.youtube.com/watch?v=hLQl3WQQoQ0"),
        ("Fix You", "https://www.youtube.com/watch?v=k4V3Mo61fJM")
    ],
    "anger": [
        ("Believer", "https://www.youtube.com/watch?v=7wtfhZwyrcc"),
        ("Stronger", "https://www.youtube.com/watch?v=PsO6ZnUZI0g")
    ],
    "neutral": [
        ("Let Her Go", "https://www.youtube.com/watch?v=RBumgq5yVrA"),
        ("Perfect", "https://www.youtube.com/watch?v=2Vv-BfVoq4g")
    ]
}

# Mood improvement logic
mood_fix = {
    "sadness": "joy",
    "anger": "neutral",
    "neutral": "joy",
    "joy": "joy"
}

# Recommend songs (random)
def recommend(emotion):
    songs = music.get(emotion, [])
    return random.sample(songs, min(2, len(songs)))

# Emojis
emoji = {
    "joy": "😄",
    "sadness": "😢",
    "anger": "😡",
    "neutral": "😐"
}

# UI
st.title("🎧 Emotion Based Music Recommender")
st.write("Type how you feel and get music recommendations 🎶")

user_input = st.text_area("How are you feeling?")

if st.button("Analyze"):
    if user_input:
        emotion, confidence = predict_emotion(user_input)

        # Mood improvement
        target_emotion = mood_fix[emotion]
        songs = recommend(target_emotion)

        st.success("Analysis Complete!")

        st.subheader(f"{emoji[emotion]} Detected Emotion: {emotion}")
        st.write(f"Confidence: {round(confidence * 100, 2)}%")

        st.write("🎵 Recommended Songs:")
        for name, link in songs:
            st.markdown(f"[{name}]({link})")