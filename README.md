# Malligai Fibernet – Churn Model and Ticket Classifier (JRBA AI / ML Developer)

A small pandas + scikit-learn project for Malligai Fibernet (MFN): clean the customer data,
predict who may leave, sort WhatsApp complaints, and prove the helper code works with pytest.

## Setup

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   or   source .venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
```

Run every command from the top folder of this repository.

## Commands

| Command | What it does |
|---|---|
| `python prep.py [path]` | Cleans `data/customers.csv` (8 rules), prints 4 summary lines, writes `out/customers_clean.csv` and `out/eda.png` |
| `python train.py` | Trains baseline, logistic, logistic_balanced and tree models, prints 5-fold CV F1, the leakage experiment, the rural/urban fairness table and business cost; writes `out/metrics.json` |
| `python tickets.py "<ticket text>"` | Trains on `data/tickets.csv` and prints the category and probability, or `needs_human` when unsure |
| `python -m pytest` | Runs all automated tests (also run by GitHub Actions) |

## Files

`prep.py` (Task 1) · `train.py` + `MODEL_CARD.md` (Task 2) · `tickets.py` (Task 3) ·
`ml_utils.py` + `tests/test_ml.py` + `BUGS.md` (Task 4)
