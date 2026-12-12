
from pathlib import Path
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

st.set_page_config(
    page_title="Sentiment Classifier",
    page_icon="💬",
    layout="centered"
)

# Load the best trained model
best_model_file = MODEL_DIR / "logisticregression_pipeline.joblib"

if not best_model_file.exists():
    best_model_file = MODEL_DIR / "randomforest_pipeline.joblib"

model = joblib.load(best_model_file)

# Application UI
st.title("💬 Sentiment Analysis")
st.write("Enter a review and let the machine learning model classify its sentiment.")

review = st.text_area(
    "Enter your review:",
    placeholder="Example: The product is amazing and works perfectly!",
    height=150
)

if st.button("Analyze Sentiment", use_container_width=True):

    if not review.strip():
        st.warning("Please enter a review first.")

    else:
        prediction = model.predict([review])[0]
        probabilities = model.predict_proba([review])[0]

        class_index = list(model.classes_).index(prediction)
        confidence = probabilities[class_index] * 100

        if prediction == "positive":
            st.success("😊 Positive Sentiment")
        else:
            st.error("😞 Negative Sentiment")

        st.metric("Prediction Confidence", f"{confidence:.2f}%")
