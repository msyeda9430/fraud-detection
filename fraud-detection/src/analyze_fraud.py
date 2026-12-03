from __future__ import annotations

from pathlib import Path

import pandas as pd

from features import build_model_frame
from risk_rules import label_risk, score_transaction


DATA_DIR = Path(__file__).resolve().parents[1] / "data"

# Risk levels from most to least severe. High and medium are flagged for fraud review.
RISK_LEVELS = ["high", "medium", "low"]
FLAGGED_LEVELS = ["high", "medium"]


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    accounts = pd.read_csv(DATA_DIR / "accounts.csv")
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")
    chargebacks = pd.read_csv(DATA_DIR / "chargebacks.csv")
    return accounts, transactions, chargebacks


def score_transactions(transactions: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    model_frame = build_model_frame(transactions, accounts)
    model_frame["risk_score"] = model_frame.apply(
        lambda row: score_transaction(row.to_dict()), axis=1
    )
    model_frame["risk_label"] = model_frame["risk_score"].apply(label_risk)
    return model_frame


def summarize_results(scored: pd.DataFrame, chargebacks: pd.DataFrame) -> pd.DataFrame:
    """Summarize transactions, confirmed fraud and fraud loss dollars by risk level.

    Always returns one row per risk level (high, medium, low), so an empty level
    shows as zero instead of disappearing.
    """
    # One loss total per transaction, so a transaction with several chargebacks counts once.
    losses = chargebacks.groupby("transaction_id", as_index=False)["loss_amount_usd"].sum()

    labeled = scored.merge(losses, on="transaction_id", how="left")
    labeled["is_chargeback"] = labeled["loss_amount_usd"].notna().astype(int)
    labeled["loss_amount_usd"] = labeled["loss_amount_usd"].fillna(0.0)
    labeled["risk_label"] = pd.Categorical(labeled["risk_label"], categories=RISK_LEVELS)

    summary = labeled.groupby("risk_label", observed=False, as_index=False).agg(
        transactions=("transaction_id", "count"),
        total_amount_usd=("amount_usd", "sum"),
        avg_amount_usd=("amount_usd", "mean"),
        chargebacks=("is_chargeback", "sum"),
        fraud_loss_usd=("loss_amount_usd", "sum"),
    )
    summary["risk_label"] = summary["risk_label"].astype(str)
    summary["chargeback_rate"] = summary["chargebacks"] / summary["transactions"]
    summary["legitimate_transactions"] = summary["transactions"] - summary["chargebacks"]

    total_loss = summary["fraud_loss_usd"].sum()
    summary["share_of_fraud_loss"] = summary["fraud_loss_usd"] / total_loss if total_loss else 0.0
    return summary


def format_usd(amount: float) -> str:
    return f"${amount:,.2f}"


def format_pct(share: float) -> str:
    return "-" if pd.isna(share) else f"{share:.1%}"


def count_of(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def describe_outcomes(summary: pd.DataFrame) -> list[str]:
    """Plain-language headline: fraud caught, fraud missed, and false positives."""
    flagged = summary[summary["risk_label"].isin(FLAGGED_LEVELS)]
    missed = summary[summary["risk_label"] == "low"]

    total_fraud = int(summary["chargebacks"].sum())
    total_loss = summary["fraud_loss_usd"].sum()
    caught_loss = flagged["fraud_loss_usd"].sum()
    caught_share = caught_loss / total_loss if total_loss else float("nan")
    false_positives_by_level = ", ".join(
        f"{int(row.legitimate_transactions)} {row.risk_label}" for row in flagged.itertuples()
    )

    return [
        f"Fraud caught: {int(flagged['chargebacks'].sum())} of "
        f"{count_of(total_fraud, 'confirmed fraud transaction')} flagged high or medium, "
        f"covering {format_usd(caught_loss)} of {format_usd(total_loss)} in fraud losses "
        f"({format_pct(caught_share)})",
        f"Fraud missed: {count_of(int(missed['chargebacks'].sum()), 'confirmed fraud transaction')} "
        f"scored low ({format_usd(missed['fraud_loss_usd'].sum())} in losses)",
        f"False positives: {count_of(int(flagged['legitimate_transactions'].sum()), 'legitimate transaction')} "
        f"flagged for review ({false_positives_by_level})",
    ]


def format_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Business-friendly risk summary table with dollar formatting and a total row."""
    totals = {
        "risk_label": "total",
        "transactions": summary["transactions"].sum(),
        "chargebacks": summary["chargebacks"].sum(),
        "legitimate_transactions": summary["legitimate_transactions"].sum(),
        "fraud_loss_usd": summary["fraud_loss_usd"].sum(),
        "share_of_fraud_loss": 1.0 if summary["fraud_loss_usd"].sum() else 0.0,
        "chargeback_rate": summary["chargebacks"].sum() / summary["transactions"].sum(),
        "total_amount_usd": summary["total_amount_usd"].sum(),
    }
    rows = pd.concat([summary, pd.DataFrame([totals])], ignore_index=True)

    return pd.DataFrame(
        {
            "Risk level": rows["risk_label"].str.capitalize(),
            "Transactions": rows["transactions"].astype(int),
            "Confirmed fraud": rows["chargebacks"].astype(int),
            "Legitimate": rows["legitimate_transactions"].astype(int),
            "Fraud loss": rows["fraud_loss_usd"].map(format_usd),
            "Share of fraud loss": rows["share_of_fraud_loss"].map(format_pct),
            "Fraud rate": rows["chargeback_rate"].map(format_pct),
            "Transaction volume": rows["total_amount_usd"].map(format_usd),
        }
    )


def main() -> None:
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)

    print("\nTop 10 scored transactions\n")
    print(
        scored[
            [
                "transaction_id",
                "account_id",
                "amount_usd",
                "device_risk_score",
                "is_international",
                "velocity_24h",
                "prior_chargebacks",
                "risk_score",
                "risk_label",
            ]
        ]
        .sort_values(["risk_score", "amount_usd"], ascending=[False, False])
        .head(10)
        .to_string(index=False)
    )

    summary = summarize_results(scored, chargebacks)
    print("\nRisk summary (high and medium risk are flagged for fraud review)\n")
    for line in describe_outcomes(summary):
        print(f"- {line}")
    print()
    print(format_summary(summary).to_string(index=False))


if __name__ == "__main__":
    main()
