"""Naive Bayes spam classifier: Streamlit demo.
BY M VENKAT NAIK, LinkedIn, Bytexl
"""
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

DATA_PATH = Path(__file__).parent / "data" / "emails.csv"
BYLINE = "BY M VENKAT NAIK, LinkedIn, Bytexl"

st.set_page_config(page_title="Naive Bayes Spam Classifier", page_icon="📧", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def train(df, test_size, alpha, seed):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=test_size, random_state=seed, stratify=df["label"]
    )
    vec = CountVectorizer()
    X_train_vec = vec.fit_transform(X_train)
    model = MultinomialNB(alpha=alpha).fit(X_train_vec, y_train)
    y_pred = model.predict(vec.transform(X_test))
    return vec, model, y_test, y_pred


df = load_data()

# ---------- Sidebar ----------
st.sidebar.header("Model settings")
test_size = st.sidebar.slider("Test set size", 0.1, 0.5, 0.25, 0.05)
alpha = st.sidebar.slider("Laplace smoothing (alpha)", 0.1, 5.0, 1.0, 0.1)
seed = st.sidebar.number_input("Random seed", 0, 999, 42)
st.sidebar.markdown("---")
st.sidebar.caption(BYLINE)

vec, model, y_test, y_pred = train(df, test_size, alpha, int(seed))

# ---------- Header ----------
st.title("📧 Naive Bayes Spam Classifier")
st.caption("Classify an email as spam or ham using P(C|X) ∝ P(C) · ∏ P(word | C)")

tab_data, tab_eval, tab_predict = st.tabs(["1. Dataset", "2. Train & Evaluate", "3. Predict"])

# ---------- Tab 1: Dataset ----------
with tab_data:
    c1, c2 = st.columns([2, 1])
    with c1:
        st.dataframe(df, width='stretch', height=380)
    with c2:
        st.metric("Total emails", len(df))
        st.bar_chart(df["label"].value_counts())

# ---------- Tab 2: Train & Evaluate ----------
with tab_eval:
    acc = accuracy_score(y_test, y_pred)
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{acc:.0%}")
    m2.metric("Training emails", len(df) - len(y_test))
    m3.metric("Vocabulary size", len(vec.vocabulary_))

    st.subheader("Confusion matrix")
    cm = pd.DataFrame(
        confusion_matrix(y_test, y_pred, labels=["ham", "spam"]),
        index=["Actual ham", "Actual spam"],
        columns=["Predicted ham", "Predicted spam"],
    )
    st.table(cm)

    st.subheader("Classification report")
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    st.dataframe(pd.DataFrame(report).T.round(2), width='stretch')

    st.subheader("Class priors  P(C)")
    priors = pd.Series(model.class_log_prior_, index=model.classes_).apply(lambda v: round(2.718281828 ** v, 3))
    st.write(priors.to_frame("prior").T)

# ---------- Tab 3: Predict ----------
with tab_predict:
    examples = {
        "Spam-like": "free offer win cash now",
        "Ham-like": "project meeting tomorrow",
        "Custom": "",
    }
    choice = st.radio("Try an example or write your own", list(examples), horizontal=True)
    text = st.text_area("Email text", value=examples[choice] or "free offer", height=100)

    if text.strip():
        X_new = vec.transform([text])
        pred = model.predict(X_new)[0]
        proba = pd.Series(model.predict_proba(X_new)[0], index=model.classes_)

        if pred == "spam":
            st.error(f"Prediction: SPAM  ({proba['spam']:.1%} confidence)")
        else:
            st.success(f"Prediction: HAM, not spam  ({proba['ham']:.1%} confidence)")

        left, right = st.columns(2)
        with left:
            st.subheader("Posterior probability")
            st.bar_chart(proba)
        with right:
            st.subheader("Word likelihoods  P(word | class)")
            words = [w for w in dict.fromkeys(text.lower().split()) if w in vec.vocabulary_]
            unknown = [w for w in dict.fromkeys(text.lower().split()) if w not in vec.vocabulary_]
            if words:
                rows = []
                for w in words:
                    idx = vec.vocabulary_[w]
                    row = {"word": w}
                    for i, c in enumerate(model.classes_):
                        row[c] = round(2.718281828 ** model.feature_log_prob_[i, idx], 4)
                    rows.append(row)
                st.dataframe(pd.DataFrame(rows).set_index("word"), width='stretch')
            if unknown:
                st.caption("Ignored (not in training vocabulary): " + ", ".join(unknown))

st.markdown("---")
st.caption(BYLINE)
