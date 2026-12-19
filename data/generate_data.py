"""
generate_data.py
----------------
Generates a synthetic German Credit Dataset and saves it to data/german_credit.csv
Run this script once before training: python data/generate_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)
N = 1000

def generate_credit_dataset(n: int = 1000) -> pd.DataFrame:
    """Generate a synthetic credit risk dataset mimicking the German Credit Dataset."""

    age              = np.random.randint(18, 75, n)
    income           = np.random.randint(15_000, 120_000, n)
    loan_amount      = np.random.randint(500, 50_000, n)
    loan_duration    = np.random.choice([6, 12, 24, 36, 48, 60], n)
    credit_history   = np.random.choice(
        ["no_credits", "all_paid", "existing_paid", "delayed_past", "critical"],
        n, p=[0.05, 0.20, 0.40, 0.20, 0.15]
    )
    purpose          = np.random.choice(
        ["car", "furniture", "education", "business", "repairs", "other"],
        n, p=[0.25, 0.20, 0.15, 0.15, 0.10, 0.15]
    )
    employment       = np.random.choice(
        ["unemployed", "<1yr", "1-4yr", "4-7yr", ">7yr"],
        n, p=[0.05, 0.15, 0.35, 0.25, 0.20]
    )
    savings          = np.random.choice(
        ["unknown", "<100", "100-500", "500-1000", ">1000"],
        n, p=[0.20, 0.30, 0.25, 0.15, 0.10]
    )
    checking_account = np.random.choice(
        ["no_account", "<0", "0-200", ">200"],
        n, p=[0.40, 0.20, 0.25, 0.15]
    )
    housing          = np.random.choice(["own", "free", "rent"], n, p=[0.70, 0.10, 0.20])
    existing_credits = np.random.randint(1, 5, n)
    num_dependents   = np.random.randint(1, 3, n)
    telephone        = np.random.choice([0, 1], n, p=[0.40, 0.60])
    foreign_worker   = np.random.choice([0, 1], n, p=[0.03, 0.97])

    # ── Risk score (deterministic-ish, so XAI can explain patterns) ──────────
    risk_score = np.zeros(n)
    risk_score += (income < 30_000) * 0.4
    risk_score += (loan_amount / np.maximum(income, 1) > 0.5) * 0.5
    risk_score += (loan_duration > 36) * 0.2
    risk_score += np.isin(credit_history, ["delayed_past", "critical"]) * 0.6
    risk_score += (checking_account == "no_account") * 0.3
    risk_score += (savings == "<100") * 0.2
    risk_score += (employment == "unemployed") * 0.4
    risk_score += (housing == "rent") * 0.15
    risk_score += (age < 25) * 0.2
    risk_score += np.random.normal(0, 0.15, n)          # noise

    target = (risk_score > 1.0).astype(int)             # 1 = bad credit risk

    df = pd.DataFrame({
        "age": age,
        "income": income,
        "loan_amount": loan_amount,
        "loan_duration": loan_duration,
        "credit_history": credit_history,
        "purpose": purpose,
        "savings": savings,
        "checking_account": checking_account,
        "employment": employment,
        "housing": housing,
        "existing_credits": existing_credits,
        "num_dependents": num_dependents,
        "telephone": telephone,
        "foreign_worker": foreign_worker,
        "risk": target,
    })
    return df


if __name__ == "__main__":
    out = Path(__file__).parent / "german_credit.csv"
    df  = generate_credit_dataset(N)
    df.to_csv(out, index=False)
    print(f"✅  Dataset saved → {out}  ({len(df)} rows, {df['risk'].mean():.1%} bad-risk)")
