"""Naive Bayes email category classifier: Streamlit demo.
BY M VENKAT NAIK, LinkedIn, Bytexl
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

DATA_PATH = Path(__file__).parent / "data" / "emails.csv"
BYLINE = "BY M VENKAT NAIK, LinkedIn, Bytexl"
CATEGORY_DESCRIPTIONS = {
    "Primary": "Personal messages, conversations, and everyday mail.",
    "Promotions": "Offers, discounts, deals, and marketing messages.",
    "Social": "Social network activity, invitations, and community updates.",
    "Updates": "Receipts, confirmations, account notices, and delivery updates.",
    "Spam": "Unsolicited or suspicious promotional messages.",
    "Trash": "Messages whose wording suggests they are obsolete or unwanted.",
}

st.set_page_config(page_title="Email Category Classifier", page_icon="📧", layout="wide")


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
classes = sorted(df["label"].unique())

# ---------- Sidebar ----------
st.sidebar.header("Model settings")
test_size = st.sidebar.slider("Test set size", 0.1, 0.5, 0.25, 0.05)
alpha = st.sidebar.slider("Laplace smoothing (alpha)", 0.1, 5.0, 1.0, 0.1)
seed = st.sidebar.number_input("Random seed", 0, 999, 42)
confidence_threshold = st.sidebar.slider("Review below confidence", 0.3, 0.95, 0.55, 0.05)
st.sidebar.markdown("---")
st.sidebar.caption(BYLINE)

vec, model, y_test, y_pred = train(df, test_size, alpha, int(seed))
predict_vec = CountVectorizer()
predict_model = MultinomialNB(alpha=alpha).fit(
    predict_vec.fit_transform(df["text"]), df["label"]
)

# ---------- Header ----------
st.title("📧 Email Category Classifier")
st.caption("Sort messages into Primary, Promotions, Social, Updates, Spam, or Trash.")

tab_data, tab_eval, tab_predict = st.tabs(["1. Dataset", "2. Train & Evaluate", "3. Classify"])

# ---------- Tab 1: Dataset ----------
with tab_data:
    counts = df["label"].value_counts().reindex(classes, fill_value=0)
    m1, m2 = st.columns(2)
    m1.metric("Total emails", len(df))
    m2.metric("Categories", len(classes))

    selected_category = st.selectbox("Filter category", ["All categories", *classes])
    search_text = st.text_input("Search email text")
    filtered_df = df
    if selected_category != "All categories":
        filtered_df = filtered_df[filtered_df["label"] == selected_category]
    if search_text.strip():
        filtered_df = filtered_df[
            filtered_df["text"].str.contains(search_text.strip(), case=False, na=False)
        ]

    left, right = st.columns([2, 1])
    with left:
        st.caption(f"Showing {len(filtered_df)} of {len(df)} emails")
        st.dataframe(filtered_df, width="stretch", height=380)
    with right:
        st.subheader("Emails by category")
        st.bar_chart(counts)

# ---------- Tab 2: Train & Evaluate ----------
with tab_eval:
    acc = accuracy_score(y_test, y_pred)
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{acc:.0%}")
    m2.metric("Training emails", len(df) - len(y_test))
    m3.metric("Vocabulary size", len(vec.vocabulary_))

    st.subheader("Confusion matrix")
    cm = pd.DataFrame(
        confusion_matrix(y_test, y_pred, labels=classes),
        index=[f"Actual {category}" for category in classes],
        columns=[f"Predicted {category}" for category in classes],
    )
    st.table(cm)

    st.subheader("Classification report")
    report = classification_report(
        y_test,
        y_pred,
        labels=classes,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    st.dataframe(pd.DataFrame(report).T.round(2), width='stretch')

    st.subheader("Class priors  P(C)")
    priors = pd.Series(np.exp(model.class_log_prior_), index=model.classes_).round(3)
    st.dataframe(priors.rename("Prior probability").to_frame(), width="stretch")

# ---------- Tab 3: Predict ----------
with tab_predict:
    examples = {
        "Primary": "Could we move our project meeting to tomorrow?",
        "Promotions": "This weekend only, save 30 percent on your order.",
        "Social": "Alex mentioned you in a new group post.",
        "Updates": "Your package has shipped and is on the way.",
        "Spam": "You won a free prize, claim your cash now.",
        "Trash": "Please delete this outdated notification.",
        "Custom": "",
    }
    choice = st.selectbox("Choose a sample or write your own", list(examples))
    text = st.text_area("Email text", value=examples[choice] or "Type or paste an email here.", height=120)

    if text.strip():
        X_new = predict_vec.transform([text])
        pred = predict_model.predict(X_new)[0]
        proba = pd.Series(
            predict_model.predict_proba(X_new)[0], index=predict_model.classes_
        )
        confidence = float(proba[pred])

        st.subheader(f"{pred}  ·  {confidence:.1%} confidence")
        st.write(CATEGORY_DESCRIPTIONS.get(pred, "Predicted email category."))
        if confidence < confidence_threshold:
            st.warning("Low-confidence result. Review this message before sorting it.")
        else:
            st.success("Confidence is above your review threshold.")

        left, right = st.columns(2)
        with left:
            st.subheader("Category probabilities")
            st.bar_chart(proba.sort_values(ascending=False))
        with right:
            st.subheader("Token likelihoods  P(word | category)")
            tokens = list(dict.fromkeys(predict_vec.build_analyzer()(text)))
            words = [word for word in tokens if word in predict_vec.vocabulary_]
            unknown = [word for word in tokens if word not in predict_vec.vocabulary_]
            if words:
                rows = []
                for word in words:
                    idx = predict_vec.vocabulary_[word]
                    row = {"word": word}
                    for i, category in enumerate(predict_model.classes_):
                        row[category] = round(
                            float(np.exp(predict_model.feature_log_prob_[i, idx])), 4
                        )
                    rows.append(row)
                st.dataframe(pd.DataFrame(rows).set_index("word"), width='stretch')
            if unknown:
                st.caption("Not in training vocabulary: " + ", ".join(unknown))

    st.caption("Trash is a text-based demo category; real inbox trash usually depends on a user action.")

st.markdown("---")
st.caption(BYLINE)
