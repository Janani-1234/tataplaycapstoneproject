"""
features.py - Shared feature engineering for Tata Play Retention Copilot.
Used by Part B training and Part D Copilot inference.
"""
import pandas as pd
import numpy as np

SNAPSHOT_DATE = pd.to_datetime("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def compute_recharge_features(df_recharges, snapshot_date=SNAPSHOT_DATE):
    """
    Computes n_success_6m, n_failed_6m, recency_days from recharges table as of snapshot_date.
    """
    df_r = df_recharges.copy()
    df_r["recharge_date"] = pd.to_datetime(df_r["recharge_date"])
    df_r = df_r[df_r["recharge_date"] <= snapshot_date]
    
    # Successful recharges
    succ = df_r[df_r["status"] == "success"].copy()
    succ_counts = succ.groupby("subscriber_id").size().rename("n_success_6m")
    last_succ = succ.groupby("subscriber_id")["recharge_date"].max()
    recency = (snapshot_date - last_succ).dt.days.rename("recency_days")
    
    # Failed recharges
    failed = df_r[df_r["status"] == "failed"].copy()
    failed_counts = failed.groupby("subscriber_id").size().rename("n_failed_6m")
    
    feats = pd.concat([succ_counts, failed_counts, recency], axis=1).reset_index()
    return feats

def build_modelling_dataframe(df_subscribers, df_recharges):
    """
    Joins computed recharge features to subscribers dataframe.
    Missing counts get 0; recency_days remains NaN if no successful recharges.
    """
    r_feats = compute_recharge_features(df_recharges)
    merged = df_subscribers.merge(r_feats, on="subscriber_id", how="left")
    merged["n_success_6m"] = merged["n_success_6m"].fillna(0).astype(int)
    merged["n_failed_6m"] = merged["n_failed_6m"].fillna(0).astype(int)
    # recency_days remains NaN for subscribers with no successful recharges
    return merged
