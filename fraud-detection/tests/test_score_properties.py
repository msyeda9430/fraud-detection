"""Properties that must hold for every combination of inputs, not just hand-picked examples:

- the score is always a whole number from 0 to 100
- making any one factor riskier never lowers the score, whatever the other factors are
"""
import itertools

import pytest

from risk_rules import score_transaction

# For each factor: values at and just below every threshold, plus extremes.
FACTOR_LEVELS = {
    "device_risk_score": [0, 39, 40, 69, 70, 100],
    "is_international": [0, 1],
    "amount_usd": [0.0, 499.99, 500.0, 999.99, 1000.0, 1_000_000.0],
    "velocity_24h": [0, 2, 3, 5, 6, 100],
    "failed_logins_24h": [0, 1, 2, 4, 5, 100],
    "prior_chargebacks": [0, 1, 2, 50],
}

# 20,736 transactions: every combination of the levels above.
EVERY_COMBINATION = [
    dict(zip(FACTOR_LEVELS, values)) for values in itertools.product(*FACTOR_LEVELS.values())
]


def test_transaction_with_no_risk_signals_scores_zero(make_tx):
    assert score_transaction(make_tx()) == 0


def test_riskiest_possible_transaction_is_capped_at_100(make_tx):
    riskiest = make_tx(
        device_risk_score=100,
        is_international=1,
        amount_usd=50_000.0,
        velocity_24h=25,
        failed_logins_24h=25,
        prior_chargebacks=5,
    )
    assert score_transaction(riskiest) == 100


def test_every_combination_of_inputs_scores_a_whole_number_from_0_to_100():
    out_of_range = []
    for tx in EVERY_COMBINATION:
        score = score_transaction(tx)
        if not (isinstance(score, int) and 0 <= score <= 100):
            out_of_range.append((tx, score))

    assert not out_of_range, (
        f"{len(out_of_range)} combinations scored outside 0-100, e.g. {out_of_range[:3]}"
    )


def test_making_any_factor_riskier_never_lowers_the_score_from_any_starting_point():
    lowered = []
    for tx in EVERY_COMBINATION:
        score = score_transaction(tx)
        for factor, levels in FACTOR_LEVELS.items():
            position = levels.index(tx[factor])
            if position + 1 == len(levels):
                continue  # already at this factor's riskiest level
            riskier_tx = {**tx, factor: levels[position + 1]}
            riskier_score = score_transaction(riskier_tx)
            if riskier_score < score:
                lowered.append((factor, tx, score, riskier_score))

    assert not lowered, (
        f"{len(lowered)} cases where a riskier value lowered the score, e.g. {lowered[:3]}"
    )


@pytest.mark.parametrize(
    "overrides, expected_score",
    [
        pytest.param(
            dict(device_risk_score=-10, amount_usd=-500.0, velocity_24h=-1,
                 failed_logins_24h=-1, prior_chargebacks=-1),
            0,
            id="negative values (refunds or bad data) score 0",
        ),
        pytest.param(
            dict(device_risk_score=10_000, is_international=1, amount_usd=1e12,
                 velocity_24h=10_000, failed_logins_24h=10_000, prior_chargebacks=10_000),
            100,
            id="absurdly large values are capped at 100",
        ),
    ],
)
def test_extreme_inputs_stay_within_0_to_100(make_tx, overrides, expected_score):
    assert score_transaction(make_tx(**overrides)) == expected_score
