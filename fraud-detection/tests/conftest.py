"""Shared pytest setup for the fraud detection tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make the modules in src/ importable (e.g. `from risk_rules import ...`) however pytest
# is started: from the project folder, the repository root, the tests folder, or an IDE.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# A transaction with no risk signals at all; it scores 0.
NO_RISK_TX = {
    "device_risk_score": 0,
    "is_international": 0,
    "amount_usd": 0.0,
    "velocity_24h": 0,
    "failed_logins_24h": 0,
    "prior_chargebacks": 0,
}


@pytest.fixture
def make_tx():
    """Build a no-risk transaction, overriding only the fields a test cares about.

    Example: make_tx(is_international=1, velocity_24h=7)
    """

    def _make_tx(**overrides):
        unknown = set(overrides) - set(NO_RISK_TX)
        assert not unknown, f"Unknown transaction fields: {sorted(unknown)}"
        return {**NO_RISK_TX, **overrides}

    return _make_tx
