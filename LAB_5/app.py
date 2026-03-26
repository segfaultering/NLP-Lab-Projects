import re
import streamlit as st
from collections import Counter

# Page config
st.set_page_config(page_title="NLP Sentence Completion", layout="wide", initial_sidebar_state="collapsed")

# Load and preprocess corpus
with open("/app/data/corpus.txt", "r") as f:
    text = f.read()

def preprocess(text):
    words = re.findall(r'\w+', text.lower())
    return words

WORDS = preprocess(text)
WORD_FREQ = Counter(WORDS)

# Build n-gram models
def build_ngrams(words, n):
    ngrams_dict = {}
    for i in range(len(words) - n + 1):
        context = tuple(words[i:i+n-1])
        next_word = words[i+n-1]
        if context not in ngrams_dict:
            ngrams_dict[context] = []
        ngrams_dict[context].append(next_word)
    return ngrams_dict

BIGRAMS = build_ngrams(WORDS, 2)
TRIGRAMS = build_ngrams(WORDS, 3)

def get_predictions(text, n=3):
    """Predict next words using trigram or bigram models."""
    words = re.findall(r'\w+', text.lower())
    
    # Try trigram first
    if len(words) >= 2:
        context = tuple(words[-2:])
        if context in TRIGRAMS:
            candidates = TRIGRAMS[context]
        else:
            context = (words[-1],)
            candidates = BIGRAMS.get(context, [])
    else:
        context = (words[-1],) if words else ()
        candidates = BIGRAMS.get(context, [])
    
    if not candidates:
        return []
    
    # Get top predictions with probabilities
    counter = Counter(candidates)
    top_predictions = counter.most_common(n)
    total = sum(cnt for _, cnt in top_predictions)
    
    results = []
    for word, count in top_predictions:
        prob = count / total
        results.append({"word": word, "probability": prob})
    
    return results

# Header
st.markdown("# 🔤 NLP Sentence Completion & N-gram Analysis")
st.markdown("**Advanced Language Model for Predicting Next Words**")
st.markdown("---")

# Tabs
tab1, tab2 = st.tabs(["🎯 Sentence Completion", "📈 Corpus Statistics"])

with tab1:
    st.markdown("Enter a word or partial sentence below. The model will predict the most likely next words.")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        input_text = st.text_input("Input Text", placeholder="Type a word or sentence...")
    with col2:
        predict_btn = st.button("Predict", use_container_width=True)
    
    if input_text:
        predictions = get_predictions(input_text, n=3)
        
        if predictions:
            st.success(f"✅ Predictions for: **'{input_text}'**")
            
            # Create table
            cols = st.columns([1, 2, 2])
            cols[0].markdown("**Rank**")
            cols[1].markdown("**Predicted Word**")
            cols[2].markdown("**Probability**")
            
            st.divider()
            
            for i, pred in enumerate(predictions, 1):
                cols = st.columns([1, 2, 2])
                cols[0].write(f"#{i}")
                cols[1].markdown(f"**{pred['word']}**")
                cols[2].write(f"{pred['probability']:.4f}")
        else:
            st.warning(f"❌ No predictions found for: '{input_text}'")
    
    # Examples
    st.markdown("### 💡 Try these examples:")
    example_cols = st.columns(4)
    examples = ["the", "she walked", "every morning", "the forest"]
    for i, example in enumerate(examples):
        with example_cols[i]:
            if st.button(f'"{example}"', use_container_width=True):
                st.session_state.example_input = example

with tab2:
    st.markdown("Information about the trained corpus and n-gram models.")
    
    total_words = len(WORDS)
    unique_words = len(WORD_FREQ)
    total_bigrams = len(BIGRAMS)
    total_trigrams = len(TRIGRAMS)
    
    # Stats metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Words", total_words)
    col2.metric("Unique Words", unique_words)
    col3.metric("Bigram Contexts", total_bigrams)
    col4.metric("Trigram Contexts", total_trigrams)
    
    st.divider()
    
    # Top 10 words
    st.markdown("### Top 10 Most Frequent Words:")
    top_words = WORD_FREQ.most_common(10)
    
    cols_header = st.columns([2, 1])
    cols_header[0].markdown("**Word**")
    cols_header[1].markdown("**Count**")
    st.divider()
    
    for word, count in top_words:
        cols = st.columns([2, 1])
        cols[0].write(word)
        cols[1].write(count)
