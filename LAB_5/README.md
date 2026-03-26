# 🔤 NLP Sentence Completion & N-gram Analysis

A web-based application that uses bigram and trigram language models to predict the next word in a sentence. Built with Streamlit and Docker for easy deployment.

---

## ✨ Features

- **🎯 Sentence Completion**: Enter a word or partial sentence to get predictions for the next word
- **📊 Top-3 Predictions**: See the most likely next words with probability scores
- **📈 Corpus Statistics**: View detailed analytics about the trained language models
- **🎨 Beautiful UI**: Clean, responsive Streamlit interface with intuitive controls
- **🐳 Easy Deployment**: Single `docker compose up` command to get started

---

## 🚀 Quick Start

### Using Docker Compose (Recommended)

```bash
cd nlp-project
docker compose up
```

Then open your browser and go to **`http://localhost:8501`**

### Local Development (Without Docker)

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 📚 How It Works

### Architecture

1. **Corpus Loading**: Pre-built English corpus (~1000 words) is loaded at startup
2. **N-gram Generation**: 
   - **Bigrams**: 2-word sequences (word pairs)
   - **Trigrams**: 3-word sequences (word triplets)
3. **Prediction Pipeline**:
   - Extract the last 1-2 words from user input
   - Look up matching trigrams or bigrams in the model
   - Count word frequencies and rank by likelihood
   - Return top 3 most probable next words

### Example Flow

```
Input: "the"
↓
Search for all bigrams starting with "the"
↓
Count frequencies: ("the", "dog")→5, ("the", "cat")→3, ("the", "bird")→2
↓
Output: 
1. dog (probability: 0.5000)
2. cat (probability: 0.3000)
3. bird (probability: 0.2000)
```

---

## 📁 Project Structure

```
nlp-project/
├── app.py                    # Main Streamlit application (clean & concise)
├── Dockerfile               # Docker container configuration
├── docker-compose.yml       # Docker Compose orchestration
├── requirements.txt         # Python dependencies (minimal)
├── data/
│   └── corpus.txt          # Pre-built English corpus
├── README.md               # This file
└── .gitignore             # Git ignore rules
```

---

## 🧠 Learning Concepts

This project demonstrates key NLP concepts from **Lab 5-A & Lab 5-B**:

### Lab 5-A: Sentence Completion
- ✅ Building bigram models
- ✅ Probability-based word prediction
- ✅ Frequency analysis
- ✅ Fallback mechanisms for unseen words

### Lab 5-B: N-gram Analysis
- ✅ Unigram, bigram, and trigram generation
- ✅ Maximum Likelihood Estimation (MLE)
- ✅ Probability calculations
- ✅ Corpus statistics and analysis

---

## 💻 Usage Guide

### Tab 1: 🎯 Sentence Completion

1. **Enter Text**: Type a word or phrase in the input box
2. **Get Predictions**: Click the "Predict" button or press Enter
3. **View Results**: See top 3 word predictions with probability scores
4. **Try Examples**: Use pre-loaded example buttons for quick testing

**Example Inputs:**
- `"the"` → predictions for words commonly following "the"
- `"she walked"` → completions for this phrase
- `"every morning"` → predictions for continuations
- `"the forest"` → likely next words

### Tab 2: 📈 Corpus Statistics

1. **View Metrics**: See total words, unique words, bigram/trigram counts
2. **Top Words**: Check the 10 most frequent words in the corpus
3. **Auto-Load**: Statistics load automatically when you open the tab

---

## 🔧 Technologies Used

| Component | Technology |
|-----------|-----------|
| **Language** | Python 3.11 |
| **UI Framework** | Streamlit 1.28.1 |
| **NLP Model** | N-gram (Bigram + Trigram) |
| **Containerization** | Docker & Docker Compose |
| **Core Libraries** | `re`, `collections.Counter` |

---

## 🎓 About the Corpus

- **Size**: ~1000 words
- **Content**: General English text with diverse vocabulary
- **Format**: Plain text, preprocessed for NLP
- **Included**: Pre-built and bundled in Docker image (no downloads needed)

---

## 📝 Code Highlights

### Core Algorithm

```python
# Bigram model building
def build_ngrams(words, n=2):
    ngrams_dict = {}
    for i in range(len(words) - n + 1):
        context = tuple(words[i:i+n-1])
        next_word = words[i+n-1]
        if context not in ngrams_dict:
            ngrams_dict[context] = []
        ngrams_dict[context].append(next_word)
    return ngrams_dict

# Prediction with frequency ranking
def get_predictions(text, n=3):
    candidates = BIGRAMS.get((text,), [])
    counter = Counter(candidates)
    return counter.most_common(n)
```

---

## 🚦 Status & Troubleshooting

### Common Issues

**Port 8501 already in use?**
```bash
docker compose down
docker compose up
```

**Want to rebuild from scratch?**
```bash
docker compose down
docker compose build --no-cache
docker compose up
```

**Need to see app logs?**
```bash
docker compose logs -f
```

---

## 📊 Performance Notes

- ⚡ **Fast Startup**: Corpus pre-loaded, no external API calls
- 🎯 **Accurate Predictions**: Based on real word frequencies
- 🔍 **Scalable**: Easy to add larger corpora
- 💾 **Lightweight**: Minimal dependencies, small Docker image

---

## 🎯 Future Enhancements

Potential improvements:
- Add support for custom corpus uploads
- Implement smoothing techniques (Laplace, Add-k)
- Add backoff models for better coverage
- Calculate perplexity scores
- Support for multiple languages
- Real-time corpus analysis visualization

---

## 📚 References

- **Lab 5-A**: Sentence Completion & Correction
- **Lab 5-B**: Language Models & N-gram Analysis
- **Concepts**: Probability, Language Models, NLP Preprocessing

---

## 👤 Author Notes

This project was built as a demonstration of NLP fundamentals using:
- Clean, readable code (no over-engineering)
- Docker for reproducibility
- Streamlit for rapid UI development
- Core NLP algorithms without heavy dependencies

Perfect for learning and understanding how language models work! 🚀

---

## 📄 License

Academic project for educational purposes.

---

**Happy predicting! 🎉**
