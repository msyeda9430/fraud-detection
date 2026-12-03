"""Each risk factor must push the score the right way, stepping up exactly at its thresholds.

Points each factor adds (see src/risk_rules.py):

    Factor              Tier                         Points
    device_risk_score   40-69 / 70 and above         10 / 25
    is_international    international (1)            15
    amount_usd          $500-$999.99 / $1,000+       10 / 25
    velocity_24h        3-5 / 6 and above            5 / 20
    failed_logins_24h   2-4 / 5 and above            10 / 20
    prior_chargebacks   1 / 2 and above              5 / 20
"""
import pytest

from risk_rules import score_transaction

# One value per tier for each factor, from least to most risky.
FACTOR_TIERS = [
    ("device_risk_score", [10, 40, 70]),
    ("is_international", [0, 1]),
    ("amount_usd", [50.0, 500.0, 1000.0]),
    ("velocity_24h", [1, 3, 6]),
    ("failed_logins_24h", [0, 2, 5]),
    ("prior_chargebacks", [0, 1, 2]),
]


@pytest.mark.parametrize(
    "factor, values",
    FACTOR_TIERS,
    ids=[f"{factor}: {' -> '.join(str(v) for v in values)}" for factor, values in FACTOR_TIERS],
)
def test_risk_factor_raises_score_at_each_riskier_tier(make_tx, factor, values):
    scores = [score_transaction(make_tx(**{factor: value})) for value in values]
    assert all(lower < higher for lower, higher in zip(scores, scores[1:])), (
        f"{factor} values {values} scored {scores}; each riskier tier must score strictly higher"
    )


# Every threshold as (factor, value just below it, value exactly at it).
THRESHOLDS = [
    ("device_risk_score", 39, 40),
    ("device_risk_score", 69, 70),
    ("is_international", 0, 1),
    ("amount_usd", 499.99, 500.0),
    ("amount_usd", 999.99, 1000.0),
    ("velocity_24h", 2, 3),
    ("velocity_24h", 5, 6),
    ("failed_logins_24h", 1, 2),
    ("failed_logins_24h", 4, 5),
    ("prior_chargebacks", 0, 1),
    ("prior_chargebacks", 1, 2),
]


@pytest.mark.parametrize(
    "factor, just_below, at_threshold",
    THRESHOLDS,
    ids=[f"{factor}: {below} -> {at}" for factor, below, at in THRESHOLDS],
)
def test_score_steps_up_exactly_at_each_threshold(make_tx, factor, just_below, at_threshold):
    below = score_transaction(make_tx(**{factor: just_below}))
    at = score_transaction(make_tx(**{factor: at_threshold}))
    assert at > below, (
        f"{factor}={at_threshold} scored {at}, not more than {factor}={just_below} ({below})"
    )


# Points added by one factor on its own, at the edges of every tier.
# This pins the current weights: if the fraud team recalibrates, update this table on purpose.
TIER_POINTS = [
    ("device_risk_score", 0, 0),
    ("device_risk_score", 39, 0),
    ("device_risk_score", 40, 10),
    ("device_risk_score", 69, 10),
    ("device_risk_score", 70, 25),
    ("device_risk_score", 100, 25),
    ("is_international", 0, 0),
    ("is_international", 1, 15),
    ("amount_usd", 0.0, 0),
    ("amount_usd", 499.99, 0),
    ("amount_usd", 500.0, 10),
    ("amount_usd", 999.99, 10),
    ("amount_usd", 1000.0, 25),
    ("amount_usd", 250_000.0, 25),
    ("velocity_24h", 0, 0),
    ("velocity_24h", 2, 0),
    ("velocity_24h", 3, 5),
    ("velocity_24h", 5, 5),
    ("velocity_24h", 6, 20),
    ("velocity_24h", 50, 20),
    ("failed_logins_24h", 0, 0),
    ("failed_logins_24h", 1, 0),
    ("failed_logins_24h", 2, 10),
    ("failed_logins_24h", 4, 10),
    ("failed_logins_24h", 5, 20),
    ("failed_logins_24h", 50, 20),
    ("prior_chargebacks", 0, 0),
    ("prior_chargebacks", 1, 5),
    ("prior_chargebacks", 2, 20),
    ("prior_chargebacks", 10, 20),
]


@pytest.mark.parametrize(
    "factor, value, expected_points",
    TIER_POINTS,
    ids=[f"{factor}={value} adds {points}" for factor, value, points in TIER_POINTS],
)
def test_factor_value_adds_expected_points(make_tx, factor, value, expected_points):
    assert score_transaction(make_tx(**{factor: value})) == expected_points


def test_points_from_different_factors_add_together(make_tx):
    tx = make_tx(
        device_risk_score=40,
        is_international=1,
        amount_usd=500.0,
        velocity_24h=3,
        failed_logins_24h=2,
        prior_chargebacks=1,
    )
    assert score_transaction(tx) == 10 + 15 + 10 + 5 + 10 + 5
