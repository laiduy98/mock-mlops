"""
Generate mock dataset for MLOps demonstration.
Simulates a customer churn prediction problem.
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)


def generate_mock_data(n_samples: int = 10000) -> pd.DataFrame:
    """
    Generate mock customer data for churn prediction.

    Features:
    - age: Customer age (18-80)
    - tenure: Months with company (0-120)
    - monthly_spend: Monthly spending amount
    - total_spend: Total spending over lifetime
    - support_tickets: Number of support tickets
    - last_login_days: Days since last login
    - subscription_type: Basic, Premium, Enterprise
    - region: North, South, East, West
    - churn: Target variable (0=No, 1=Yes)
    """
    # Generate basic features
    age = np.random.randint(18, 81, n_samples)
    tenure = np.random.randint(0, 121, n_samples)
    monthly_spend = np.random.uniform(10, 200, n_samples)
    total_spend = monthly_spend * tenure
    support_tickets = np.random.poisson(2, n_samples)
    last_login_days = np.random.exponential(30, n_samples)
    last_login_days = np.clip(last_login_days, 0, 365)

    # Categorical features
    subscription_type = np.random.choice(
        ["Basic", "Premium", "Enterprise"],
        n_samples,
        p=[0.5, 0.35, 0.15]
    )
    region = np.random.choice(
        ["North", "South", "East", "West"],
        n_samples,
        p=[0.3, 0.25, 0.25, 0.2]
    )

    # Create target variable (churn) with some logic
    # Higher churn probability for: low tenure, high support tickets,
    # long time since last login, low monthly spend
    churn_prob = (
        0.1 +  # base probability
        (1 / (tenure + 1)) * 0.3 +  # inverse tenure effect
        (support_tickets / 10) * 0.2 +  # support tickets effect
        (last_login_days / 365) * 0.2 -  # inactivity effect
        (monthly_spend / 200) * 0.1  # spend effect (negative)
    )
    churn_prob = np.clip(churn_prob, 0, 1)
    churn = np.random.binomial(1, churn_prob)

    # Create DataFrame
    df = pd.DataFrame({
        "age": age,
        "tenure": tenure,
        "monthly_spend": monthly_spend,
        "total_spend": total_spend,
        "support_tickets": support_tickets,
        "last_login_days": last_login_days,
        "subscription_type": subscription_type,
        "region": region,
        "churn": churn
    })

    # Introduce some missing values (5% random missing)
    missing_mask = np.random.random(df.shape) < 0.05
    df = df.mask(missing_mask)

    return df


def main():
    """Generate and save mock dataset."""
    # Create output directory
    output_dir = Path("/home/kd-lai/Documents/Projects/test-cookie/data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate datasets
    print("Generating training data...")
    train_df = generate_mock_data(n_samples=10000)
    train_df.to_csv(output_dir / "train.csv", index=False)
    print(f"Saved {len(train_df)} rows to {output_dir / 'train.csv'}")

    print("Generating test data...")
    test_df = generate_mock_data(n_samples=2000)
    test_df.to_csv(output_dir / "test.csv", index=False)
    print(f"Saved {len(test_df)} rows to {output_dir / 'test.csv'}")

    # Display sample statistics
    print("\n" + "="*50)
    print("Dataset Statistics:")
    print("="*50)
    print(f"\nTraining set shape: {train_df.shape}")
    print(f"Test set shape: {test_df.shape}")
    print(f"\nChurn distribution (train):")
    print(train_df["churn"].value_counts(normalize=True))
    print(f"\nMissing values per column (train):")
    print(train_df.isnull().sum())
    print(f"\nFirst few rows:")
    print(train_df.head())


if __name__ == "__main__":
    main()
