# Sentiment Analyzer - NLP Lab 6 Project

A minimal sentiment analyzer built with Streamlit using the Naive Bayes approach from NLP Lab 6.

## Features

- **Bigram-based Naive Bayes classifier** - Uses CountVectorizer with unigram and bigram features
- **IMDB Dataset Training** - Trains on 25,000 movie reviews
- **Simple Web Interface** - Streamlit app for interactive sentiment analysis
- **Docker Containerized** - Run with a single `docker compose up` command

## Architecture

- `train.py` - Training script that loads IMDB dataset, trains Naive Bayes model, and saves it
- `app.py` - Streamlit web application for sentiment prediction
- `Dockerfile` - Container setup (trains model on startup, runs Streamlit)
- `docker-compose.yml` - Docker Compose configuration

## Usage

### Option 1: Docker Compose (Recommended)

```bash
cd sentiment_analyzer
docker compose up
```

The container will:
1. Install dependencies
2. Train the model on IMDB dataset (~2-3 minutes first time)
3. Start Streamlit app on `http://localhost:8501`

### Option 2: Local Development

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## How It Works

1. **Training Phase**: Uses `CountVectorizer` with bigram features to create feature vectors from IMDB reviews
2. **Classification**: Trains `MultinomialNB` (Naive Bayes) classifier on vectorized reviews
3. **Prediction**: Converts user input text to features and predicts sentiment (Positive/Negative) with confidence score

## Notes

- Model training happens on container startup and takes ~2-3 minutes
- First `docker compose up` will be slower due to model training
- Subsequent runs will be faster (model is trained once per container)
- The app listens on port 8501
