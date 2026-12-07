"""
part_a.py - Audit, clean, store in SQLite, and execute analytical SQL queries for Tata Play Copilot.
"""
import os
import shutil
import sqlite3
import pandas as pd
import numpy as np

def run_part_a():
    raw_sub_path = os.path.join("data", "raw", "subscribers.csv")
    raw_rech_path = os.path.join("data", "raw", "recharges.csv")
    raw_plan_path = os.path.join("data", "raw", "plans.csv")

    clean_dir = os.path.join("data", "clean")
    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs("sql", exist_ok=True)

    print("=== TASK 2: AUDITING RAW TABLES ===")
    df_raw_subs = pd.read_csv(raw_sub_path, keep_default_na=False)
    df_raw_rech = pd.read_csv(raw_rech_path, keep_default_na=False)

    print(f"Raw Subscribers Shape: {df_raw_subs.shape}")
    print(f"Raw Recharges Shape: {df_raw_rech.shape}")

    # Subscribers audit
    subs_dup_count = df_raw_subs.duplicated().sum()
    subs_distinct_ids = df_raw_subs["subscriber_id"].nunique()
    subs_blank_age = (df_raw_subs["age"] == "").sum()
    
    # Age outside 10-100
    def is_outside_10_100(val):
        if val == "": return False
        try:
            v = float(val)
            return v < 10 or v > 100
        except:
            return True
    subs_age_outliers = df_raw_subs["age"].apply(is_outside_10_100).sum()
    subs_blank_pay = (df_raw_subs["payment_mode"] == "").sum()
    subs_city_spellings = df_raw_subs["city"].nunique()
    subs_autorenew_spellings = df_raw_subs["auto_renew"].nunique()
    subs_blank_next_cycle = (df_raw_subs["next_cycle_recharge_inr"] == "").sum()

    print(f"Subscribers Audit: {len(df_raw_subs)} rows, {subs_dup_count} exact duplicate rows, {subs_distinct_ids} distinct subscriber_id")
    print(f"Blank age: {subs_blank_age}, age outside 10-100: {subs_age_outliers}, blank payment_mode: {subs_blank_pay}")
    print(f"City spellings: {subs_city_spellings}, auto_renew spellings: {subs_autorenew_spellings}, blank next_cycle: {subs_blank_next_cycle}")

    # Recharges audit
    rech_dup_count = df_raw_rech.duplicated().sum()
    rech_distinct_ids = df_raw_rech["recharge_id"].nunique()
    def is_non_numeric(val):
        try:
            float(val)
            return False
        except:
            return True
    rech_non_num_amt = df_raw_rech["amount_inr"].apply(is_non_numeric).sum()
    rech_status_spellings = df_raw_rech["status"].nunique()
    raw_sub_id_set = set(df_raw_subs["subscriber_id"])
    rech_orphan_subs = (~df_raw_rech["subscriber_id"].isin(raw_sub_id_set)).sum()

    print(f"Recharges Audit: {len(df_raw_rech)} rows, {rech_dup_count} exact duplicate rows, {rech_distinct_ids} distinct recharge_id")
    print(f"Non-numeric amounts: {rech_non_num_amt}, status spellings: {rech_status_spellings}, orphan recharge rows: {rech_orphan_subs}")

    # Missing counts and percentages for both raw tables
    print("\nSubscribers Missing Summary:")
    for col in df_raw_subs.columns:
        n_blank = (df_raw_subs[col] == "").sum()
        pct = (n_blank / len(df_raw_subs)) * 100
        print(f"  {col}: {n_blank} ({pct:.2f}%)")

    print("\nRecharges Missing Summary:")
    for col in df_raw_rech.columns:
        n_blank = (df_raw_rech[col] == "").sum()
        pct = (n_blank / len(df_raw_rech)) * 100
        print(f"  {col}: {n_blank} ({pct:.2f}%)")

    print("\n=== TASK 3: CLEAN SUBSCRIBERS ===")
    df_clean_subs = df_raw_subs.drop_duplicates().copy()
    print(f"After dropping exact duplicates: {len(df_clean_subs)} rows")

    # City mapping: trim spaces, lowercase, map
    city_map = {
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "madras": "Chennai",
        "chennai": "Chennai",
        "calcutta": "Kolkata",
        "kolkata": "Kolkata",
        "new delhi": "Delhi",
        "delhi": "Delhi",
        "hyd": "Hyderabad",
        "hyderabad": "Hyderabad",
        "pune": "Pune"
    }
    df_clean_subs["city"] = df_clean_subs["city"].str.strip().str.lower().map(city_map)
    print("Cleaned city counts:")
    print(df_clean_subs["city"].value_counts())

    # auto_renew mapping to Yes / No
    auto_map = {
        "yes": "Yes", "y": "Yes", "no": "No", "n": "No"
    }
    df_clean_subs["auto_renew"] = df_clean_subs["auto_renew"].str.strip().str.lower().map(auto_map)
    print("Cleaned auto_renew counts:")
    print(df_clean_subs["auto_renew"].value_counts())

    # Age: convert outside 10-100 to missing value
    def clean_age(val):
        if val == "" or pd.isna(val):
            return np.nan
        try:
            v = float(val)
            if 10 <= v <= 100:
                return v
            return np.nan
        except:
            return np.nan
    df_clean_subs["age"] = df_clean_subs["age"].apply(clean_age)
    
    # payment_mode: replace "" with np.nan
    df_clean_subs["payment_mode"] = df_clean_subs["payment_mode"].replace("", np.nan)

    # next_cycle_recharge_inr: replace "" with np.nan
    df_clean_subs["next_cycle_recharge_inr"] = pd.to_numeric(df_clean_subs["next_cycle_recharge_inr"].replace("", np.nan), errors="coerce")

    # Convert numeric fields
    numeric_cols = ["tenure_months", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
                    "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d", "churned"]
    for c in numeric_cols:
        df_clean_subs[c] = pd.to_numeric(df_clean_subs[c])

    missing_age = df_clean_subs["age"].isna().sum()
    missing_pay = df_clean_subs["payment_mode"].isna().sum()
    churned_count = (df_clean_subs["churned"] == 1).sum()
    churn_rate = churned_count / len(df_clean_subs)

    print(f"Missing age: {missing_age}, Missing payment_mode: {missing_pay}")
    print(f"Churned subscribers: {churned_count} ({churn_rate*100:.2f}%)")

    # Save clean subscribers
    clean_subs_path = os.path.join(clean_dir, "subscribers.csv")
    df_clean_subs.to_csv(clean_subs_path, index=False)
    print(f"Saved {clean_subs_path}")

    print("\n=== TASK 4: CLEAN RECHARGES ===")
    df_clean_rech = df_raw_rech.drop_duplicates().copy()
    valid_sub_ids = set(df_clean_subs["subscriber_id"])
    df_clean_rech = df_clean_rech[df_clean_rech["subscriber_id"].isin(valid_sub_ids)].copy()
    print(f"After dropping duplicates and orphan subscribers: {len(df_clean_rech)} rows")

    # Lower-case status
    df_clean_rech["status"] = df_clean_rech["status"].str.strip().str.lower()
    print("Status counts:")
    print(df_clean_rech["status"].value_counts())

    # Map subscriber monthly recharge
    sub_monthly_map = df_clean_subs.set_index("subscriber_id")["monthly_recharge_inr"].to_dict()

    rebuilt_count = 0
    clean_amts = []
    for idx, row in df_clean_rech.iterrows():
        val = str(row["amount_inr"]).strip()
        try:
            num = float(val)
            clean_amts.append(num)
        except:
            rebuilt_count += 1
            sid = row["subscriber_id"]
            clean_amts.append(float(sub_monthly_map[sid]))
    df_clean_rech["amount_inr"] = clean_amts
    print(f"Rebuilt amounts count: {rebuilt_count}")

    # Parse recharge_date
    df_clean_rech["recharge_date"] = pd.to_datetime(df_clean_rech["recharge_date"]).dt.strftime("%Y-%m-%d")

    tot_succ_amt = df_clean_rech[df_clean_rech["status"] == "success"]["amount_inr"].sum()
    print(f"Total successful recharge amount: INR {tot_succ_amt:,.2f}")

    # Save clean recharges & copy plans
    clean_rech_path = os.path.join(clean_dir, "recharges.csv")
    df_clean_rech.to_csv(clean_rech_path, index=False)
    print(f"Saved {clean_rech_path}")

    clean_plan_path = os.path.join(clean_dir, "plans.csv")
    shutil.copyfile(raw_plan_path, clean_plan_path)
    df_plans = pd.read_csv(clean_plan_path)
    print(f"Saved {clean_plan_path}")

    print("\n=== TASK 5: STORE AND QUERY ===")
    db_path = os.path.join("data", "tataplay.db")
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)

    df_clean_subs.to_sql("subscribers", conn, if_exists="replace", index=False)
    df_clean_rech.to_sql("recharges", conn, if_exists="replace", index=False)
    df_plans.to_sql("plans", conn, if_exists="replace", index=False)
    print(f"Stored clean tables in {db_path}")

    # Define the 4 SQL queries
    q1 = """
-- Q1: Revenue by plan
SELECT 
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_amount,
    COUNT(DISTINCT r.subscriber_id) AS distinct_subscribers
FROM recharges r
INNER JOIN subscribers s ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;
""".strip()

    q2 = """
-- Q2: Subscribers who never successfully recharged
SELECT 
    s.subscriber_id,
    s.tenure_months,
    s.city,
    s.plan_id
FROM subscribers s
LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id AND r.status = 'success'
WHERE r.recharge_id IS NULL;
""".strip()

    q3 = """
-- Q3: Ranking within a city
WITH city_spends AS (
    SELECT 
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_spend
    FROM subscribers s
    INNER JOIN recharges r ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT 
    subscriber_id,
    city,
    total_spend,
    RANK() OVER (PARTITION BY city ORDER BY total_spend DESC) AS rnk,
    DENSE_RANK() OVER (PARTITION BY city ORDER BY total_spend DESC) AS dense_rnk,
    ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_spend DESC, subscriber_id ASC) AS row_num
FROM city_spends;
""".strip()

    q4 = """
-- Q4: Running total for subscriber TP00010
SELECT 
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010' AND status = 'success';
""".strip()

    # Save queries to sql/queries.sql
    with open(os.path.join("sql", "queries.sql"), "w") as f:
        f.write(f"{q1}\n\n{q2}\n\n{q3}\n\n{q4}\n")
    print("Saved sql/queries.sql")

    # Run Q1
    print("\n--- Q1 Results ---")
    df_q1 = pd.read_sql_query(q1, conn)
    print(df_q1.to_string(index=False))

    # Confirm one row of Q1 with pandas groupby
    m_df = df_clean_rech[df_clean_rech["status"] == "success"].merge(
        df_clean_subs, on="subscriber_id"
    ).merge(df_plans, on="plan_id")
    gb_prem = m_df[m_df["plan_name"] == "Premium"]
    print(f"Pandas check Premium: SUM={gb_prem['amount_inr'].sum()}, AVG={gb_prem['amount_inr'].mean():.2f}, DISTINCT_SUBS={gb_prem['subscriber_id'].nunique()}")

    # Run Q2
    print("\n--- Q2 Results ---")
    df_q2 = pd.read_sql_query(q2, conn)
    print(f"Never successfully recharged count: {len(df_q2)}")
    print(f"Of whom tenure_months == 0: {(df_q2['tenure_months'] == 0).sum()}")

    # Run Q3
    print("\n--- Q3 Results ---")
    df_q3 = pd.read_sql_query(q3, conn)
    rank1_per_city = df_q3[df_q3["rnk"] == 1].groupby("city")["subscriber_id"].count()
    print("Subscribers with RANK() == 1 per city:")
    print(rank1_per_city)
    print("\nKolkata first four rows:")
    kol_top4 = df_q3[df_q3["city"] == "Kolkata"].head(4)
    print(kol_top4[["subscriber_id", "total_spend", "rnk", "dense_rnk", "row_num"]].to_string(index=False))

    # Run Q4
    print("\n--- Q4 Results ---")
    df_q4 = pd.read_sql_query(q4, conn)
    print(df_q4.to_string(index=False))

    conn.close()

if __name__ == "__main__":
    run_part_a()
