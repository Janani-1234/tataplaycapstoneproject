"""
part_c.py - Customer segmentation, spend regression with Ridge/Lasso, and revenue at risk ranking.
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso

def run_part_c():
    os.makedirs("outputs", exist_ok=True)
    df_subs = pd.read_csv("data/clean/subscribers.csv")
    df_test_scores = pd.read_csv("outputs/test_scores.csv")

    print("=== TASK 1: CLUSTER WITH K-MEANS ===")
    cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
    X_clust = df_subs[cluster_cols].copy()

    scaler_clust = StandardScaler()
    X_clust_scaled = scaler_clust.fit_transform(X_clust)

    kmeans_results = []
    print("K-Means Sweep (K=2 to 8):")
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        km.fit(X_clust_scaled)
        sil = silhouette_score(X_clust_scaled, km.labels_)
        kmeans_results.append({
            "K": k,
            "inertia": km.inertia_,
            "silhouette": sil
        })
        print(f"  K={k}: Inertia = {km.inertia_:.1f}, Silhouette = {sil:.3f}")

    # Choose K=4
    final_k = 4
    km_final = KMeans(n_clusters=final_k, n_init=10, random_state=42)
    km_final.fit(X_clust_scaled)
    df_subs["cluster"] = km_final.labels_

    print("\n=== TASK 2: PROFILE, NAME AND ASSIGN ===")
    # Profile each cluster
    cluster_profiles = []
    for c_id in range(final_k):
        sub_c = df_subs[df_subs["cluster"] == c_id]
        size = len(sub_c)
        m_tenure = sub_c["tenure_months"].mean()
        m_hours = sub_c["hours_watched_per_week"].mean()
        m_spend = sub_c["monthly_recharge_inr"].mean()
        c_churn_rate = sub_c["churned"].mean()
        cluster_profiles.append({
            "cluster_id": c_id,
            "size": size,
            "mean_tenure": m_tenure,
            "mean_hours": m_hours,
            "mean_spend": m_spend,
            "churn_rate": c_churn_rate
        })
    df_prof = pd.DataFrame(cluster_profiles)
    print("Cluster Profiles (preliminary):")
    print(df_prof.to_string(index=False))

    # Name clusters based on business characteristics:
    # Segment with highest mean monthly recharge -> "Premium"
    # Segment with highest churn rate -> "At-Risk"
    # Other two: "Budget / Casual" and "Family Mainstay"
    prem_id = df_prof.loc[df_prof["mean_spend"].idxmax(), "cluster_id"]
    atrisk_id = df_prof.loc[df_prof["churn_rate"].idxmax(), "cluster_id"]
    
    remaining_ids = [c for c in range(final_k) if c not in (prem_id, atrisk_id)]
    # Distinguish remaining by spend or hours
    rem1, rem2 = remaining_ids[0], remaining_ids[1]
    if df_prof.loc[df_prof["cluster_id"] == rem1, "mean_spend"].values[0] < df_prof.loc[df_prof["cluster_id"] == rem2, "mean_spend"].values[0]:
        budget_id, family_id = rem1, rem2
    else:
        budget_id, family_id = rem2, rem1

    segment_name_map = {
        prem_id: "Premium",
        atrisk_id: "At-Risk",
        budget_id: "Budget",
        family_id: "Family"
    }

    df_prof["segment_name"] = df_prof["cluster_id"].map(segment_name_map)
    rec_actions = {
        "Premium": "VIP concierge support & priority device upgrades",
        "At-Risk": "Proactive outreach & discounted renewal retention offers",
        "Budget": "Value-pack cross-sells & low-cost add-on trials",
        "Family": "Multi-screen discounts & entertainment bundle incentives"
    }
    df_prof["recommended_action"] = df_prof["segment_name"].map(rec_actions)
    print("\nNamed Cluster Profiles:")
    print(df_prof[["cluster_id", "segment_name", "size", "mean_tenure", "mean_hours", "mean_spend", "churn_rate", "recommended_action"]].to_string(index=False))

    # New subscriber by hand assignment: tenure 4 months, 15 hours/week, monthly recharge INR 520
    new_sub = np.array([4.0, 15.0, 520.0])
    # Hand calculation:
    scaled_new_sub = (new_sub - scaler_clust.mean_) / scaler_clust.scale_
    print(f"\nHand Scaled New Subscriber: {scaled_new_sub}")
    
    centroids = km_final.cluster_centers_
    distances = np.linalg.norm(centroids - scaled_new_sub, axis=1)
    for c_id in range(final_k):
        s_name = segment_name_map[c_id]
        print(f"  Distance to Centroid {c_id} ({s_name}): {distances[c_id]:.4f}")
    
    hand_assigned_cluster = np.argmin(distances)
    hand_assigned_name = segment_name_map[hand_assigned_cluster]
    predict_assigned_cluster = km_final.predict(scaled_new_sub.reshape(1, -1))[0]
    predict_assigned_name = segment_name_map[predict_assigned_cluster]
    print(f"Hand assigned nearest: Cluster {hand_assigned_cluster} ({hand_assigned_name}) with distance {distances[hand_assigned_cluster]:.4f}")
    print(f"kmeans.predict agrees: {hand_assigned_cluster == predict_assigned_cluster} ({predict_assigned_name})")

    # Write outputs/segments.csv: subscriber_id, segment_id, segment_name
    df_subs["segment_id"] = df_subs["cluster"]
    df_subs["segment_name"] = df_subs["segment_id"].map(segment_name_map)
    segments_csv_path = os.path.join("outputs", "segments.csv")
    df_subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(segments_csv_path, index=False)
    print(f"Saved {segments_csv_path} with {len(df_subs)} rows.")

    print("\n=== TASK 3: COLLINEARITY & SPEND MODEL WITH RIDGE AND LASSO ===")
    watch_cols = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
    corr_matrix = df_subs[watch_cols].corr()
    print("Viewing Metrics Correlation Matrix:")
    print(corr_matrix.round(3))
    print("\nPairs with absolute correlation > 0.9:")
    for i in range(len(watch_cols)):
        for j in range(i + 1, len(watch_cols)):
            c_val = corr_matrix.iloc[i, j]
            if abs(c_val) > 0.9:
                print(f"  {watch_cols[i]} - {watch_cols[j]}: {c_val:.3f}")

    # Spend model on non-churned subscribers
    df_non_churn = df_subs[df_subs["churned"] == 0].copy()
    spend_features = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week",
                      "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d"]
    X_spend = df_non_churn[spend_features]
    y_spend = df_non_churn["next_cycle_recharge_inr"]

    X_sp_train, X_sp_test, y_sp_train, y_sp_test = train_test_split(
        X_spend, y_spend, test_size=0.2, random_state=42
    )
    print(f"\nSpend Model Split: {len(X_sp_train)} train rows, {len(X_sp_test)} test rows")

    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

    # Linear Regression
    pipe_lr_spend = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    pipe_lr_spend.fit(X_sp_train, y_sp_train)
    y_sp_pred_lr = pipe_lr_spend.predict(X_sp_test)
    r2_lr = r2_score(y_sp_test, y_sp_pred_lr)
    mae_lr = mean_absolute_error(y_sp_test, y_sp_pred_lr)
    rmse_lr = root_mean_squared_error(y_sp_test, y_sp_pred_lr)
    print(f"Linear Regression: Test R2 = {r2_lr:.4f}, MAE = {mae_lr:.2f}, RMSE = {rmse_lr:.2f}")

    # Ridge
    pipe_ridge = Pipeline([("scaler", StandardScaler()), ("model", Ridge())])
    gs_ridge = GridSearchCV(pipe_ridge, {"model__alpha": alphas}, cv=5, scoring="r2")
    gs_ridge.fit(X_sp_train, y_sp_train)
    best_ridge_alpha = gs_ridge.best_params_["model__alpha"]
    best_ridge_pipe = gs_ridge.best_estimator_
    y_sp_pred_ridge = best_ridge_pipe.predict(X_sp_test)
    r2_ridge = r2_score(y_sp_test, y_sp_pred_ridge)
    mae_ridge = mean_absolute_error(y_sp_test, y_sp_pred_ridge)
    rmse_ridge = root_mean_squared_error(y_sp_test, y_sp_pred_ridge)
    print(f"Ridge: Best alpha = {best_ridge_alpha}, CV R2 = {gs_ridge.best_score_:.4f}, Test R2 = {r2_ridge:.4f}, MAE = {mae_ridge:.2f}, RMSE = {rmse_ridge:.2f}")

    # Lasso
    pipe_lasso = Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=10000, random_state=42))])
    gs_lasso = GridSearchCV(pipe_lasso, {"model__alpha": alphas}, cv=5, scoring="r2")
    gs_lasso.fit(X_sp_train, y_sp_train)
    best_lasso_alpha = gs_lasso.best_params_["model__alpha"]
    best_lasso_pipe = gs_lasso.best_estimator_
    y_sp_pred_lasso = best_lasso_pipe.predict(X_sp_test)
    r2_lasso = r2_score(y_sp_test, y_sp_pred_lasso)
    mae_lasso = mean_absolute_error(y_sp_test, y_sp_pred_lasso)
    rmse_lasso = root_mean_squared_error(y_sp_test, y_sp_pred_lasso)
    print(f"Lasso: Best alpha = {best_lasso_alpha}, CV R2 = {gs_lasso.best_score_:.4f}, Test R2 = {r2_lasso:.4f}, MAE = {mae_lasso:.2f}, RMSE = {rmse_lasso:.2f}")

    # Inspect Lasso coefficients
    lasso_coefs = best_lasso_pipe.named_steps["model"].coef_
    print("\nLasso Coefficients (alpha = 0.1):")
    zero_coefs = []
    for f, c in zip(spend_features, lasso_coefs):
        print(f"  {f:25s}: {c:+.4f}")
        if abs(c) < 1e-6:
            zero_coefs.append(f)
    print(f"Zeroed features by Lasso: {zero_coefs}")

    # Stability experiment
    print("\nStability Experiment across 5 random 80% subsamples:")
    lr_hours_coefs = []
    ridge_hours_coefs = []
    hours_idx = spend_features.index("hours_watched_per_week")

    for k in range(5):
        sub_sample = X_sp_train.sample(frac=0.8, random_state=k)
        y_sub_sample = y_sp_train.loc[sub_sample.index]

        p_lr = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
        p_lr.fit(sub_sample, y_sub_sample)
        lr_hours_coefs.append(p_lr.named_steps["model"].coef_[hours_idx])

        p_rd = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))])
        p_rd.fit(sub_sample, y_sub_sample)
        ridge_hours_coefs.append(p_rd.named_steps["model"].coef_[hours_idx])

    std_pop_lr = np.std(lr_hours_coefs, ddof=0)
    std_samp_lr = np.std(lr_hours_coefs, ddof=1)
    std_pop_ridge = np.std(ridge_hours_coefs, ddof=0)
    std_samp_ridge = np.std(ridge_hours_coefs, ddof=1)

    print(f"Linear Regression hours_watched_per_week coefs: {[round(x, 2) for x in lr_hours_coefs]}")
    print(f"  Population std (ddof=0): {std_pop_lr:.3f}, Sample std (ddof=1): {std_samp_lr:.3f}")
    print(f"Ridge (alpha=30) hours_watched_per_week coefs: {[round(x, 2) for x in ridge_hours_coefs]}")
    print(f"  Population std (ddof=0): {std_pop_ridge:.3f}, Sample std (ddof=1): {std_samp_ridge:.3f}")

    print("\n=== TASK 4: REVENUE AT RISK ===")
    # Predict next cycle recharge for all 480 Part B test subscribers
    # Merge test scores with subscribers features and segments
    test_merged = df_test_scores.merge(df_subs[spend_features + ["subscriber_id", "segment_name"]], on="subscriber_id")
    
    # Predict with best Ridge pipeline
    X_test_spend = test_merged[spend_features]
    predicted_next_recharge = best_ridge_pipe.predict(X_test_spend)
    test_merged["predicted_next_recharge_inr"] = np.round(predicted_next_recharge, 2)
    test_merged["revenue_at_risk_inr"] = np.round(test_merged["churn_probability"] * test_merged["predicted_next_recharge_inr"], 2)

    # Sort descending by revenue at risk
    retention_priority = test_merged.sort_values("revenue_at_risk_inr", ascending=False).head(15)
    
    # Required columns: subscriber_id, churn_probability, predicted_next_recharge_inr, revenue_at_risk_inr, segment_name, churned
    out_priority = retention_priority[["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]]
    priority_path = os.path.join("outputs", "retention_priority.csv")
    out_priority.to_csv(priority_path, index=False)
    print(f"Saved {priority_path} with top 15 subscribers:")
    print(out_priority.to_string(index=False))

    tot_rev_at_risk = out_priority["revenue_at_risk_inr"].sum()
    n_actually_churned = out_priority["churned"].sum()
    print(f"\nTop 15 Total Revenue at Risk: INR {tot_rev_at_risk:,.2f}")
    print(f"Actually churned in top 15: {n_actually_churned} of 15 ({(n_actually_churned/15)*100:.1f}%)")

if __name__ == "__main__":
    run_part_c()
