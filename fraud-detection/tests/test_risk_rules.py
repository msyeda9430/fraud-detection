import pytest

from risk_rules import label_risk, score_transaction

# A transaction that already has some risk (amount $600 = +10, 2 failed logins = +10).
# Starting above zero means a rule that wrongly *subtracts* risk lowers the score
# visibly instead of being hidden by the 0-100 cap.
BASE_TX = {
    "device_risk_score": 10,
    "is_international": 0,
    "amount_usd": 600,
    "velocity_24h": 1,
    "failed_logins_24h": 2,
    "prior_chargebacks": 0,
}


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


def test_international_adds_risk():
    domestic = score_transaction(BASE_TX)
    international = score_transaction({**BASE_TX, "is_international": 1})
    assert international > domestic


def test_high_velocity_adds_more_risk_than_moderate_velocity():
    normal = score_transaction({**BASE_TX, "velocity_24h": 1})
    moderate = score_transaction({**BASE_TX, "velocity_24h": 3})
    high = score_transaction({**BASE_TX, "velocity_24h": 6})
    assert normal < moderate < high


def test_high_risk_device_adds_more_risk_than_medium_risk_device():
    low = score_transaction({**BASE_TX, "device_risk_score": 10})
    medium = score_transaction({**BASE_TX, "device_risk_score": 40})
    high = score_transaction({**BASE_TX, "device_risk_score": 70})
    assert low < medium < high


def test_prior_chargebacks_add_risk():
    none = score_transaction({**BASE_TX, "prior_chargebacks": 0})
    one = score_transaction({**BASE_TX, "prior_chargebacks": 1})
    several = score_transaction({**BASE_TX, "prior_chargebacks": 2})
    assert none < one < several


@pytest.mark.parametrize(
    "signal, values",
    [
        ("device_risk_score", range(0, 101)),
        ("is_international", [0, 1]),
        ("amount_usd", [0, 499.99, 500, 999.99, 1000, 10_000]),
        ("velocity_24h", range(0, 16)),
        ("failed_logins_24h", range(0, 11)),
        ("prior_chargebacks", range(0, 6)),
    ],
)
def test_riskier_signal_never_lowers_score(signal, values):
    """Guardrail: making any one signal riskier must never make the score go down."""
    scores = [score_transaction({**BASE_TX, signal: value}) for value in values]
    assert scores == sorted(scores)


@pytest.mark.parametrize(
    "tx",
    [
        # Known fraud 50003 (data/chargebacks.csv): $1,250 gift cards, risky device,
        # international, 6 transactions in 24h, 5 failed logins.
        {
            "device_risk_score": 81,
            "is_international": 1,
            "amount_usd": 1250.0,
            "velocity_24h": 6,
            "failed_logins_24h": 5,
            "prior_chargebacks": 0,
        },
        # Known fraud 50019: a $75 purchase at 10 transactions in 24h, a
        # card-testing pattern that the amount rule alone cannot catch.
        {
            "device_risk_score": 83,
            "is_international": 1,
            "amount_usd": 75.0,
            "velocity_24h": 10,
            "failed_logins_24h": 8,
            "prior_chargebacks": 1,
        },
    ],
    ids=["50003_large_gift_card", "50019_small_card_testing"],
)
def test_known_fraud_profiles_are_labeled_high(tx):
    assert label_risk(score_transaction(tx)) == "high"


def test_score_is_capped_at_100():
    riskiest = {
        "device_risk_score": 99,
        "is_international": 1,
        "amount_usd": 50_000,
        "velocity_24h": 20,
        "failed_logins_24h": 20,
        "prior_chargebacks": 5,
    }
    assert score_transaction(riskiest) == 100
