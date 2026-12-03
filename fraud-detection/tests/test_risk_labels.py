"""Cut-offs between labels: low is below 30, medium is 30-59, high is 60 and above."""
import pytest

from risk_rules import label_risk, score_transaction

SEVERITY = {"low": 0, "medium": 1, "high": 2}


@pytest.mark.parametrize(
    "score, expected_label",
    [(0, "low"), (29, "low"), (30, "medium"), (59, "medium"), (60, "high"), (100, "high")],
    ids=lambda value: str(value),
)
def test_score_gets_the_right_label_at_each_cutoff(score, expected_label):
    assert label_risk(score) == expected_label


def test_label_never_gets_less_severe_as_the_score_rises():
    labels = [label_risk(score) for score in range(0, 101)]
    severities = [SEVERITY[label] for label in labels]

    assert severities == sorted(severities)
    assert set(labels) == {"low", "medium", "high"}


# Points come in steps of 5, so 25 and 55 are the closest reachable scores below each cut-off.
@pytest.mark.parametrize(
    "overrides, expected_score, expected_label",
    [
        pytest.param(dict(device_risk_score=70), 25, "low",
                     id="25 points (risky device alone) is low"),
        pytest.param(dict(device_risk_score=40, amount_usd=500.0, failed_logins_24h=2), 30, "medium",
                     id="30 points is medium"),
        pytest.param(dict(device_risk_score=70, amount_usd=1000.0, velocity_24h=3), 55, "medium",
                     id="55 points is medium"),
        pytest.param(dict(device_risk_score=70, amount_usd=1000.0, failed_logins_24h=2), 60, "high",
                     id="60 points is high"),
    ],
)
def test_scored_transaction_either_side_of_a_cutoff_gets_the_right_label(
    make_tx, overrides, expected_score, expected_label
):
    score = score_transaction(make_tx(**overrides))
    assert score == expected_score
    assert label_risk(score) == expected_label
