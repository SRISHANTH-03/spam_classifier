# Email Category Classifier

A Streamlit app that trains a Multinomial Naive Bayes model to sort sample emails into six categories: Primary, Promotions, Social, Updates, Spam, and Trash. The included dataset has 20 labeled examples per category.

## Features

- Filter and search the labeled dataset.
- Adjust the test split, smoothing strength, random seed, and low-confidence review threshold.
- Inspect held-out accuracy, a confusion matrix, per-category metrics, and class priors.
- Classify sample or custom email text with category probabilities and token likelihoods.
- Review low-confidence predictions before sorting.

Trash is a text classification category in this demo. The app does not connect to an inbox or delete messages.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Project files

- `app.py`: Streamlit interface, model training, evaluation, and classification.
- `data/emails.csv`: labeled email text (`text`, `label`).
- `.streamlit/config.toml`: Streamlit theme configuration.
- `requirements.txt`: Python dependencies.