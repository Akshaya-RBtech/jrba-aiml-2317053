import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----

# ---------- ml_utils: one test per bug ----------
def test_encode_labels_ignores_case_and_spaces():           # bug 1
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_labels_unknown_raises_keyerror():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_split_and_scale_fits_on_training_rows_only():      # bug 2
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12
    a, b, c, d, scaler = ml_utils.split_and_scale(X, y)
    assert (len(a), len(b), sum(d)) == (30, 10, 3)
    assert a.mean(axis=0) == pytest.approx([0, 0], abs=1e-6)


def test_threshold_values():                                # bug 3
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]


Y_TRUE = [1, 0, 1, 1, 0, 0, 1, 0]
Y_PRED = [1, 0, 0, 1, 1, 0, 0, 0]


def test_confusion_counts_fp_fn_not_swapped():              # bug 4
    assert ml_utils.confusion_counts(Y_TRUE, Y_PRED) == (3, 1, 2, 2)


def test_precision_recall_values():
    assert ml_utils.precision_recall(Y_TRUE, Y_PRED) == (0.667, 0.5)


def test_precision_recall_zero_division():                  # bug 5
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)


def test_f1_is_harmonic_mean():                             # bug 6
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0


# ---------- prep.py ----------
def test_clean_customers_does_not_change_input():
    raw = prep.load_raw("data/customers.csv")
    before = raw.copy()
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_clean_customers_rules(customers):
    assert set(customers["plan"]) == {"Basic", "Plus", "Pro"}
    assert customers["churned"].sum() == 158
    assert customers["customer_id"].is_unique
    assert (customers["tenure_months"] >= 1).all()
    assert customers["avg_speed_mbps"].isna().sum() == 31


def test_churn_rate_by_payment_mode(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert rates.to_dict() == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}


def test_prep_main_writes_files(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    shutil.copy(ROOT / "data" / "customers.csv", tmp_path / "data" / "customers.csv")
    assert prep.main([]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "Raw rows: 621" and lines[1] == "Clean rows: 600"
    assert (tmp_path / "out" / "customers_clean.csv").exists()
    assert (tmp_path / "out" / "eda.png").exists()


# ---------- train.py ----------
def test_split_data_sizes(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    assert (len(X_train), len(X_test), int(y_test.sum())) == (450, 150, 40)


def test_features_have_no_leakage_or_ids():
    for bad in ["final_bill_raised", "customer_id", "area", "area_type"]:
        assert bad not in train.FEATURES


def test_group_report_hidden_case():
    rep = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert rep.loc["A"].tolist() == [2, 0.0, 50.0, 0.0]
    assert rep.loc["B"].tolist() == [3, 100.0, 66.7, 0.667]


def test_train_main_writes_metrics(customers, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    shutil.copy(ROOT / "data" / "customers.csv", tmp_path / "data" / "customers.csv")
    assert train.main([]) == 0
    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert set(metrics) == {"baseline", "logistic", "logistic_balanced", "tree", "leakage"}
    assert metrics["logistic_balanced"]["confusion"] == [[78, 32], [16, 24]]
    assert "CV F1" in capsys.readouterr().out


# ---------- tickets.py ----------
@pytest.fixture(scope="module")
def ticket_model():
    df = pd.read_csv("data/tickets.csv")
    model, metrics, X_test, y_test = tickets.train_and_evaluate(df)
    return model, metrics


def test_ticket_metrics(ticket_model):
    _, metrics = ticket_model
    assert metrics == {"accuracy": 0.967, "macro_f1": 0.963}


def test_top_words(ticket_model):
    model, _ = ticket_model
    assert tickets.top_words(model, "no_connection", 3) == ["internet", "no", "no internet"]


def test_predict_ticket_and_needs_human(ticket_model):
    model, _ = ticket_model
    assert tickets.predict_ticket(model, "Net not working since morning")[0] == "no_connection"
    category, p = tickets.predict_ticket(model, "hello")
    assert category == "needs_human" and p < 0.5


def test_tickets_main_usage_message(capsys):
    assert tickets.main([]) == 1
    assert "Usage" in capsys.readouterr().err


def test_tickets_main_prints_category(capsys):
    assert tickets.main(["bill amount double this month"]) == 0
    assert capsys.readouterr().out.startswith("billing (")
