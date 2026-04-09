import streamlit as st
import pandas as pd
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="📩",
    layout="centered"
)

st.title("📩 SMS Spam Detector")
st.markdown(
    "Trained on the **SMS Spam Collection** dataset using "
    "TF-IDF features and three classical ML models."
)

# ── Train once and cache ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading dataset and training models…")
def train_models():
    # Task 1 – Load dataset
    dataset = load_dataset("sms_spam", split="train")
    data = pd.DataFrame(dataset)[["sms", "label"]]
    data.columns = ["text", "label"]

    # Task 2 – Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        data["text"], data["label"], test_size=0.2, random_state=53
    )

    # Task 3 – TF-IDF vectorisation
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf  = vectorizer.transform(X_test)

    # Task 4 – Fit the three models
    nb  = MultinomialNB()
    svm = SVC(kernel="linear", probability=True)
    lr  = LogisticRegression()

    nb.fit(X_train_tfidf,  y_train)
    svm.fit(X_train_tfidf, y_train)
    lr.fit(X_train_tfidf,  y_train)

    # Task 5 – Accuracy comparison
    models = {"Naive Bayes": nb, "SVM": svm, "Logistic Regression": lr}
    results = [
        {
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, m.predict(X_test_tfidf)), 4),
        }
        for name, m in models.items()
    ]
    comparison_df = pd.DataFrame(results)

    # Detailed classification reports (dict format for easy display)
    reports = {
        name: classification_report(
            y_test,
            m.predict(X_test_tfidf),
            target_names=["Ham", "Spam"],
            output_dict=True,
        )
        for name, m in models.items()
    }

    return vectorizer, models, comparison_df, reports


vectorizer, models, comparison_df, reports = train_models()

# ── Sidebar – Model performance ───────────────────────────────────────────────
with st.sidebar:
    st.header("📊 Model Performance")
    st.dataframe(comparison_df.set_index("Model"), use_container_width=True)

    st.markdown("---")
    selected_report = st.selectbox(
        "Detailed report for:", list(models.keys())
    )
    report_df = pd.DataFrame(reports[selected_report]).transpose()
    # Keep only the meaningful rows
    report_df = report_df.loc[["Ham", "Spam", "accuracy", "macro avg", "weighted avg"]]
    st.dataframe(report_df.round(2), use_container_width=True)

# ── Main – Prediction ─────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🔍 Classify a Message")

user_input = st.text_area(
    "Type or paste an SMS message below:",
    placeholder="e.g. Congratulations! You've won a $1,000 gift card. Click here to claim.",
    height=120,
)

chosen_model = st.selectbox("Choose a classifier:", list(models.keys()))

if st.button("Classify", type="primary"):
    if not user_input.strip():
        st.warning("Please enter a message first.")
    else:
        vec   = vectorizer.transform([user_input])
        model = models[chosen_model]
        pred  = model.predict(vec)[0]
        prob  = model.predict_proba(vec)[0]  # works because SVC has probability=True

        label      = "🚨 SPAM" if pred == 1 else "✅ HAM"
        confidence = prob[pred]

        if pred == 1:
            st.error(f"**{label}** — Confidence: {confidence:.1%}")
        else:
            st.success(f"**{label}** — Confidence: {confidence:.1%}")

        # Show confidence bar for both classes
        st.markdown("**Class probabilities:**")
        prob_df = pd.DataFrame(
            {"Class": ["Ham", "Spam"], "Probability": [prob[0], prob[1]]}
        ).set_index("Class")
        st.bar_chart(prob_df)

# ── Try all three models at once ──────────────────────────────────────────────
st.markdown("---")
st.subheader("⚡ Compare All Models on This Message")

if st.button("Run All Models"):
    if not user_input.strip():
        st.warning("Please enter a message first.")
    else:
        vec = vectorizer.transform([user_input])
        rows = []
        for name, model in models.items():
            pred = model.predict(vec)[0]
            prob = model.predict_proba(vec)[0]
            rows.append({
                "Model":      name,
                "Prediction": "🚨 Spam" if pred == 1 else "✅ Ham",
                "Ham %":      f"{prob[0]:.1%}",
                "Spam %":     f"{prob[1]:.1%}",
            })
        st.table(pd.DataFrame(rows).set_index("Model"))

st.markdown("---")
st.caption("NLP Lab 7 Mini-Project · SMS Spam Detection · Mohsin Pervaiz F23607009")
