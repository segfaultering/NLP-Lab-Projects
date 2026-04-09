# 📩 SMS Spam Detector

A simple, interactive SMS spam classification web app built as a mini-project
for **NLP Lab 7**. It trains three classical ML models on the SMS Spam
Collection dataset and lets you classify any message in real time through a
clean Streamlit GUI — all containerized with Docker.

---

## 🚀 Quick Start

The entire app runs with a single command. No environment setup, no manual
installs.

**Prerequisites:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) must be installed and running.

```
git clone https://github.com/your-username/spam-detector.git
cd spam-detector
docker compose up --build
```

Then open your browser and go to **http://localhost:8501**

> The first run will take a minute or two — Docker needs to build the image,
> install dependencies, and download the dataset. Every run after that is
> near-instant.

---

## ✨ Features

- **Real-time classification** — type any message and instantly see if it's
  Spam or Ham
- **Three models to choose from** — Naive Bayes, SVM, and Logistic Regression
- **Confidence scores** — see how sure the model is, with a probability bar
  chart for both classes
- **Compare all models at once** — run all three classifiers side by side on
  the same message
- **Model performance sidebar** — accuracy scores and full classification
  reports (precision, recall, F1) for every model

---

## 🖼️ App Preview

| Classify a Message | Compare All Models |
|---|---|
| Prediction result with confidence score and probability chart | Side-by-side table of all three model predictions |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| GUI | [Streamlit](https://streamlit.io/) |
| ML Models | [scikit-learn](https://scikit-learn.org/) |
| Feature Extraction | TF-IDF (`TfidfVectorizer`) |
| Dataset | [sms_spam via Hugging Face Datasets](https://huggingface.co/datasets/sms_spam) |
| Containerization | [Docker](https://www.docker.com/) / Docker Compose |
| Language | Python 3.11 |

---

## 📁 Project Structure

```
spam-detector/
│
├── app.py                 # Streamlit app — all UI and ML logic
├── Dockerfile             # Container image definition
├── docker-compose.yml     # Single-command orchestration
├── requirements.txt       # Python dependencies
└── README.md
```

---

## 🧠 How It Works

This project directly implements the concepts covered in NLP Lab 7:

1. **Load Data** — The `sms_spam` dataset is pulled from Hugging Face and
   loaded into a Pandas DataFrame.

2. **Train/Test Split** — Data is split 80/20 for training and evaluation,
   with a fixed `random_state` for reproducibility.

3. **TF-IDF Vectorization** — Raw SMS text is converted into numerical
   features using `TfidfVectorizer` with English stop-word removal and a
   vocabulary cap of 5,000 features.

4. **Model Training** — Three classifiers are trained and compared:
   - **Multinomial Naive Bayes** — fast and effective for sparse text data
   - **Linear SVM** — maximizes the margin between spam and ham
   - **Logistic Regression** — directly estimates class probabilities

5. **Evaluation** — Accuracy, precision, recall, and F1-score are computed
   for each model and displayed in the sidebar.

6. **Live Prediction** — New messages are transformed using the *same*
   vectorizer fitted on training data and passed to whichever model the user
   selects.

---

## 📊 Model Results

Results on the 20% held-out test set:

| Model | Accuracy |
|---|---|
| Naive Bayes | ~97.7% |
| SVM | ~98.3% |
| Logistic Regression | ~97.0% |

> SVM edges out the other two, but all three perform strongly on this dataset.

---

## 🔧 Configuration

No configuration is needed. If you want to tweak model parameters, everything
lives in the `train_models()` function inside `app.py`.

To stop the app:

```bash
docker compose down
```

---

## 📋 Requirements

All dependencies are handled automatically inside Docker:

```
streamlit
scikit-learn
datasets
pandas
```

---

## 👤 Author

**Mohsin Pervaiz** — F23607009  
National University of Technology (NUTECH)  
BS Artificial Intelligence — Natural Language Processing Lab

---

## 📄 License

This project is for academic purposes.