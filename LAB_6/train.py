"""
Training script for sentiment analyzer using Naive Bayes approach from NLP Lab 6
"""
import pickle
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from datasets import load_dataset

def train_sentiment_model(output_path="model.pkl", vectorizer_path="vectorizer.pkl"):
    """
    Train sentiment analyzer using Naive Bayes on IMDB dataset
    Saves model and vectorizer for later use
    """
    print("Loading IMDB dataset...")
    dataset = load_dataset("imdb")
    
    train_texts = dataset['train']['text']
    train_labels = np.array(dataset['train']['label'])
    
    print(f"Training on {len(train_texts)} samples...")
    
    # Create feature vectors using CountVectorizer (bigram based)
    print("Creating feature vectors...")
    vectorizer = CountVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_texts)
    
    # Train Naive Bayes classifier
    print("Training Naive Bayes classifier...")
    model = MultinomialNB()
    model.fit(X_train, train_labels)
    
    print(f"Model trained successfully!")
    print(f"Vectorizer vocab size: {len(vectorizer.vocabulary_)}")
    
    # Save model and vectorizer
    with open(output_path, 'wb') as f:
        pickle.dump(model, f)
    
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    
    print(f"Model saved to {output_path}")
    print(f"Vectorizer saved to {vectorizer_path}")

if __name__ == "__main__":
    train_sentiment_model()
