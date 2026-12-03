import pandas as pd
import pytest

from analyze_fraud import (
    describe_outcomes,
    format_summary,
    load_inputs,
    score_transactions,
    summarize_results,
)


def make_scored(rows):
    return pd.DataFrame(rows, columns=["transaction_id", "amount_usd", "risk_label"])


def make_chargebacks(rows):
    return pd.DataFrame(
        {
            "transaction_id": pd.Series([r[0] for r in rows], dtype="int64"),
            "loss_amount_usd": pd.Series([r[1] for r in rows], dtype="float64"),
        }
    )


# 2 high (1 fraud), 1 medium (legitimate), 1 low (fraud that was missed).
SCORED = make_scored(
    [
        (1, 1000.0, "high"),
        (2, 200.0, "high"),
        (3, 300.0, "medium"),
        (4, 50.0, "low"),
    ]
)
CHARGEBACKS = make_chargebacks([(1, 900.0), (4, 50.0)])


def test_summary_lists_every_risk_level_in_severity_order():
    scored = make_scored([(1, 100.0, "low"), (2, 50.0, "medium")])
    summary = summarize_results(scored, make_chargebacks([]))

    assert summary["risk_label"].tolist() == ["high", "medium", "low"]
    high = summary.set_index("risk_label").loc["high"]
    assert high["transactions"] == 0
    assert high["fraud_loss_usd"] == 0


def test_summary_reports_fraud_loss_dollars_and_false_positives_by_level():
    summary = summarize_results(SCORED, CHARGEBACKS).set_index("risk_label")

    assert summary.loc["high", "transactions"] == 2
    assert summary.loc["high", "chargebacks"] == 1
    assert summary.loc["high", "legitimate_transactions"] == 1
    assert summary.loc["high", "fraud_loss_usd"] == 900.0
    assert summary.loc["medium", "fraud_loss_usd"] == 0.0
    assert summary.loc["low", "fraud_loss_usd"] == 50.0
    assert summary.loc["high", "share_of_fraud_loss"] == pytest.approx(900 / 950)
    assert summary.loc["high", "chargeback_rate"] == pytest.approx(0.5)


def test_multiple_chargebacks_on_one_transaction_are_counted_once():
    scored = make_scored([(1, 1000.0, "high")])
    chargebacks = make_chargebacks([(1, 400.0), (1, 100.0)])
    high = summarize_results(scored, chargebacks).set_index("risk_label").loc["high"]

    assert high["transactions"] == 1
    assert high["chargebacks"] == 1
    assert high["fraud_loss_usd"] == 500.0


def test_describe_outcomes_explains_caught_missed_and_false_positives():
    lines = describe_outcomes(summarize_results(SCORED, CHARGEBACKS))

    assert lines == [
        "Fraud caught: 1 of 2 confirmed fraud transactions flagged high or medium, "
        "covering $900.00 of $950.00 in fraud losses (94.7%)",
        "Fraud missed: 1 confirmed fraud transaction scored low ($50.00 in losses)",
        "False positives: 2 legitimate transactions flagged for review (1 high, 1 medium)",
    ]


def test_format_summary_is_readable_and_includes_a_total_row():
    table = format_summary(summarize_results(SCORED, CHARGEBACKS))

    assert table["Risk level"].tolist() == ["High", "Medium", "Low", "Total"]
    total = table.set_index("Risk level").loc["Total"]
    assert total["Transactions"] == 4
    assert total["Fraud loss"] == "$950.00"
    assert total["Share of fraud loss"] == "100.0%"


def test_all_known_fraud_in_sample_data_is_flagged_for_review():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    known_fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]

    assert len(known_fraud) == len(chargebacks)
    assert set(known_fraud["risk_label"]) <= {"high", "medium"}
