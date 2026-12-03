# Naive Bayes Spam Classifier (Streamlit)

BY M VENKAT NAIK, LinkedIn, Bytexl

A small Streamlit app that trains a Multinomial Naive Bayes model on a 40-email
dataset (20 spam, 20 ham) and predicts whether a new email is spam.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Structure
- `app.py`: the Streamlit app (dataset, train/evaluate, predict tabs)
- `data/emails.csv`: labelled emails (`text`, `label`)
- `.streamlit/config.toml`: maroon and black theme
