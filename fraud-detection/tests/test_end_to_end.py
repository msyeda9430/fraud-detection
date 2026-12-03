"""End-to-end checks on the sample data in data/: load, join, score, label and summarize."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from analyze_fraud import DATA_DIR, load_inputs, score_transactions, summarize_results

PROJECT_DIR = Path(__file__).resolve().parents[1]
KNOWN_FRAUD_IDS = pd.read_csv(DATA_DIR / "chargebacks.csv")["transaction_id"].tolist()


@pytest.fixture(scope="module")
def sample():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    return transactions, chargebacks, scored


def test_sample_data_contains_known_fraud_to_check():
    # Guards the per-chargeback test below from silently running zero cases.
    assert len(KNOWN_FRAUD_IDS) > 0


@pytest.mark.parametrize("transaction_id", KNOWN_FRAUD_IDS, ids=lambda t: f"chargeback {t}")
def test_known_chargeback_is_not_labeled_low_risk(sample, transaction_id):
    _, _, scored = sample
    rows = scored[scored["transaction_id"] == transaction_id]

    assert len(rows) == 1, f"chargeback {transaction_id} has {len(rows)} scored transactions"
    row = rows.iloc[0]
    assert row["risk_label"] != "low", (
        f"known fraud {transaction_id} scored {row['risk_score']} ({row['risk_label']})"
    )


def test_scoring_keeps_exactly_one_row_per_transaction(sample):
    transactions, _, scored = sample
    assert len(scored) == len(transactions)
    assert scored["transaction_id"].is_unique


def test_every_transaction_matches_an_account(sample):
    # A transaction with no account would silently get no prior-chargeback risk.
    _, _, scored = sample
    unmatched = scored.loc[scored["prior_chargebacks"].isna(), "transaction_id"].tolist()
    assert not unmatched, f"transactions with no matching account: {unmatched}"


def test_every_sample_transaction_scores_0_to_100_with_a_valid_label(sample):
    _, _, scored = sample
    assert scored["risk_score"].between(0, 100).all()
    assert set(scored["risk_label"]) <= {"low", "medium", "high"}


def test_summary_has_no_fraud_losses_in_low_risk_and_accounts_for_every_dollar(sample):
    _, chargebacks, scored = sample
    summary = summarize_results(scored, chargebacks).set_index("risk_label")

    assert summary.loc["low", "chargebacks"] == 0
    assert summary.loc["low", "fraud_loss_usd"] == 0
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())


def test_analysis_script_runs_from_any_folder_and_reports_no_missed_fraud(tmp_path):
    result = subprocess.run(
        [sys.executable, str(PROJECT_DIR / "src" / "analyze_fraud.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stderr
    assert "Fraud missed: 0 confirmed fraud transactions scored low" in result.stdout
