"""
Streamlit app for sentiment analysis using trained Naive Bayes model
"""
import streamlit as st
import pickle
import os

def load_model_and_vectorizer():
    """Load the trained model and vectorizer"""
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def predict_sentiment(text, model, vectorizer):
    """
    Predict sentiment for given text
    Returns: sentiment label (0=Negative, 1=Positive) and confidence
    """
    X = vectorizer.transform([text])
    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]
    confidence = max(probabilities) * 100
    
    return prediction, confidence

st.set_page_config(page_title="Sentiment Analyzer", layout="centered")

st.title("🎬 Sentiment Analyzer")
st.caption("Powered by Naive Bayes with Bigram Features")

# Load model
if not os.path.exists("model.pkl") or not os.path.exists("vectorizer.pkl"):
    st.error("❌ Model files not found. Please run training first.")
    st.stop()

model, vectorizer = load_model_and_vectorizer()

# Main interface
text_input = st.text_area("Enter a movie review:", placeholder="Type your review here...", height=150)

if st.button("Analyze Sentiment", type="primary"):
    if text_input.strip():
        prediction, confidence = predict_sentiment(text_input, model, vectorizer)
        
        # Display results
        sentiment = "😊 POSITIVE" if prediction == 1 else "😞 NEGATIVE"
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Sentiment", sentiment)
        with col2:
            st.metric("Confidence", f"{confidence:.1f}%")
        
        st.divider()
        
        # Additional info
        if prediction == 1:
            st.success(f"This review is **POSITIVE** (Confidence: {confidence:.1f}%)")
        else:
            st.error(f"This review is **NEGATIVE** (Confidence: {confidence:.1f}%)")
    else:
        st.warning("Please enter some text to analyze.")

st.divider()
st.caption("Built with Streamlit | NLP Lab 6 Project")
