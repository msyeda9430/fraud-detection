"""Realistic transactions: typical fraud must be labeled high, everyday purchases low.

Several scenarios mirror real rows in data/ (transaction IDs noted).
"""
import pytest

from risk_rules import label_risk, score_transaction


def tx(device, international, amount, velocity, failed_logins, prior_chargebacks):
    return {
        "device_risk_score": device,
        "is_international": international,
        "amount_usd": amount,
        "velocity_24h": velocity,
        "failed_logins_24h": failed_logins,
        "prior_chargebacks": prior_chargebacks,
    }


TYPICAL_FRAUD = [
    pytest.param(tx(83, 1, 75.00, 10, 8, 1),
                 id="card testing: small international purchases in a burst (like 50019)"),
    pytest.param(tx(81, 1, 1250.00, 6, 5, 0),
                 id="cross-border gift card cash-out on a risky device (like 50003)"),
    pytest.param(tx(72, 1, 49.99, 9, 7, 3),
                 id="repeat offender: 3 prior chargebacks, rapid small purchases (like 50014)"),
    pytest.param(tx(75, 0, 1500.00, 2, 6, 0),
                 id="account takeover: domestic, many failed logins, risky device, large purchase"),
]


@pytest.mark.parametrize("transaction", TYPICAL_FRAUD)
def test_typical_fraud_pattern_is_labeled_high_risk(transaction):
    score = score_transaction(transaction)
    assert label_risk(score) == "high", f"scored {score}"


EVERYDAY_PURCHASES = [
    pytest.param(tx(8, 0, 45.20, 1, 0, 0), id="weekly grocery run (like 50001)"),
    pytest.param(tx(12, 0, 14.99, 1, 0, 0), id="streaming subscription renewal"),
    pytest.param(tx(15, 0, 120.00, 1, 0, 0), id="home goods on a trusted phone (like 50020)"),
    pytest.param(tx(34, 0, 89.00, 1, 1, 0), id="clothing purchase after one mistyped password"),
    pytest.param(tx(9, 0, 35.00, 1, 0, 1),
                 id="groceries from a customer with one old chargeback (like 50016)"),
]


@pytest.mark.parametrize("transaction", EVERYDAY_PURCHASES)
def test_normal_everyday_purchase_is_labeled_low_risk(transaction):
    score = score_transaction(transaction)
    assert label_risk(score) == "low", f"scored {score}"


UNUSUAL_BUT_LEGITIMATE = [
    pytest.param(tx(55, 0, 2400.00, 1, 0, 0),
                 id="large travel booking from a familiar device (like 50018)"),
    pytest.param(tx(10, 1, 300.00, 1, 0, 0), id="customer shopping abroad on their usual device"),
]


@pytest.mark.parametrize("transaction", UNUSUAL_BUT_LEGITIMATE)
def test_one_unusual_trait_on_an_otherwise_normal_purchase_is_not_high_risk(transaction):
    score = score_transaction(transaction)
    assert label_risk(score) != "high", f"scored {score}"


def test_borderline_fraud_just_under_the_top_tiers_is_still_flagged_for_review():
    # Known fraud 50008: device score 68 and velocity 5 sit just below the top tiers.
    score = score_transaction(tx(68, 1, 620.00, 5, 3, 0))
    assert label_risk(score) in {"medium", "high"}, f"scored {score}"
