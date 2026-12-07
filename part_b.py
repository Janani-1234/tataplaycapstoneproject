"""
part_b.py - Churn modeling pipeline, leakage prevention, cost-based threshold tuning, and evaluation.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from features import NUMERIC_FEATURES, CATEGORICAL_FEATURES, ALL_FEATURES, build_modelling_dataframe

def run_part_b():
    os.makedirs("outputs", exist_ok=True)
    df_subs = pd.read_csv("data/clean/subscribers.csv")
    df_rech = pd.read_csv("data/clean/recharges.csv")

    print("=== TASK 2: BUILD MODELLING TABLE, SPLIT, AND LEAKAGE EXPERIMENT ===")
    df_model = build_modelling_dataframe(df_subs, df_rech)
    print(f"Modelling table shape: {df_model.shape}")
    print(f"Subscribers with missing recency_days: {df_model['recency_days'].isna().sum()}")

    # Stratified 3-way split: 80% train_val, 20% test (random_state=42)
    # Then 25% of train_val as val, 75% as train (random_state=42) -> 60/20/20
    X = df_model[ALL_FEATURES]
    y = df_model["churned"]
    sub_ids = df_model["subscriber_id"]

    X_train_val, X_test, y_train_val, y_test, id_train_val, id_test = train_test_split(
        X, y, sub_ids, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val, id_train, id_val = train_test_split(
        X_train_val, y_train_val, id_train_val, test_size=0.25, stratify=y_train_val, random_state=42
    )

    print(f"Split sizes - Train: {len(X_train)} (churn: {y_train.sum()}), Val: {len(X_val)} (churn: {y_val.sum()}), Test: {len(X_test)} (churn: {y_test.sum()})")

    # Leakage experiment: closure_request_logged and next_cycle_recharge_inr
    leak_cols_num = ["next_cycle_recharge_inr"]
    leak_cols_cat = ["closure_request_logged"]

    # Preprocessor builder helper
    def make_preprocessor(num_cols, cat_cols):
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        return ColumnTransformer([
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols)
        ])

    prep_leak = make_preprocessor(NUMERIC_FEATURES + leak_cols_num, CATEGORICAL_FEATURES + leak_cols_cat)
    pipe_leak = Pipeline([
        ("preprocessor", prep_leak),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    
    # Train data with leakage
    X_train_leak = df_model.loc[X_train.index, ALL_FEATURES + leak_cols_num + leak_cols_cat]
    X_val_leak = df_model.loc[X_val.index, ALL_FEATURES + leak_cols_num + leak_cols_cat]

    pipe_leak.fit(X_train_leak, y_train)
    y_val_pred_leak = pipe_leak.predict(X_val_leak)
    acc_leak = accuracy_score(y_val, y_val_pred_leak)
    f1_leak = f1_score(y_val, y_val_pred_leak)
    print(f"With Leakage: Accuracy={acc_leak:.3f}, Churn F1={f1_leak:.3f}")

    # Without leakage
    prep_clean = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    pipe_clean_rf = Pipeline([
        ("preprocessor", prep_clean),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    pipe_clean_rf.fit(X_train, y_train)
    y_val_pred_clean = pipe_clean_rf.predict(X_val)
    acc_clean = accuracy_score(y_val, y_val_pred_clean)
    f1_clean = f1_score(y_val, y_val_pred_clean)
    print(f"Without Leakage: Accuracy={acc_clean:.3f}, Churn F1={f1_clean:.3f}")

    print("\n=== TASK 3: PREPROCESS WITHOUT LEAKAGE ===")
    prep = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    prep.fit(X_train)
    X_train_trans = prep.transform(X_train)
    print(f"Transformed output columns count: {X_train_trans.shape[1]}")
    
    learned_median_age = prep.named_transformers_["num"].named_steps["imputer"].statistics_[NUMERIC_FEATURES.index("age")]
    tenure_idx = NUMERIC_FEATURES.index("tenure_months")
    learned_mean_tenure = prep.named_transformers_["num"].named_steps["scaler"].mean_[tenure_idx]
    full_data_mean_tenure = df_model["tenure_months"].mean()
    print(f"Learned median age: {learned_median_age:.1f}")
    print(f"Learned mean tenure (train): {learned_mean_tenure:.2f} vs Full-data mean tenure: {full_data_mean_tenure:.2f}")
    print(f"Any missing values in transformed matrix: {np.isnan(X_train_trans).any()}")

    print("\n=== TASK 4: BASELINE, SIMPLE MODELS, AND OVERFITTING ===")
    # Majority baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    y_val_dummy = dummy.predict(X_val)
    print(f"Majority Baseline - Val Acc: {accuracy_score(y_val, y_val_dummy):.3f}, Val F1: {f1_score(y_val, y_val_dummy):.3f}")

    # Logistic Regression pipeline
    pipe_lr = Pipeline([
        ("preprocessor", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42))
    ])
    pipe_lr.fit(X_train, y_train)
    y_val_lr = pipe_lr.predict(X_val)
    print(f"Logistic Regression - Acc: {accuracy_score(y_val, y_val_lr):.3f}, Prec: {precision_score(y_val, y_val_lr):.3f}, Rec: {recall_score(y_val, y_val_lr):.3f}, F1: {f1_score(y_val, y_val_lr):.3f}")

    # Unrestricted Decision Tree vs Default Random Forest
    pipe_dt_unres = Pipeline([
        ("preprocessor", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ])
    pipe_dt_unres.fit(X_train, y_train)
    train_acc_dt = accuracy_score(y_train, pipe_dt_unres.predict(X_train))
    val_f1_dt = f1_score(y_val, pipe_dt_unres.predict(X_val))

    train_acc_rf = accuracy_score(y_train, pipe_clean_rf.predict(X_train))
    val_f1_rf = f1_score(y_val, pipe_clean_rf.predict(X_val))
    print(f"Unrestricted Decision Tree - Train Acc: {train_acc_dt:.3f}, Val F1: {val_f1_dt:.3f}")
    print(f"Default Random Forest - Train Acc: {train_acc_rf:.3f}, Val F1: {val_f1_rf:.3f}")

    # Decision tree max_depth sweep from 1 to 10
    print("\nDecision Tree Max Depth Sweep (1 to 10):")
    dt_sweep_records = []
    for d in range(1, 11):
        dt_pipe = Pipeline([
            ("preprocessor", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("classifier", DecisionTreeClassifier(max_depth=d, random_state=42))
        ])
        dt_pipe.fit(X_train, y_train)
        t_acc = accuracy_score(y_train, dt_pipe.predict(X_train))
        v_f1 = f1_score(y_val, dt_pipe.predict(X_val))
        dt_sweep_records.append({"max_depth": d, "train_accuracy": t_acc, "val_f1": v_f1})
        print(f"  Depth {d:2d}: Train Acc = {t_acc:.3f}, Val Churn F1 = {v_f1:.3f}")

    print("\n=== TASK 5: TUNE WITH CROSS-VALIDATION ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # LR GridSearch
    param_grid_lr = {"classifier__C": [0.01, 0.1, 1, 10, 100]}
    gs_lr = GridSearchCV(pipe_lr, param_grid_lr, cv=cv, scoring="f1", n_jobs=-1)
    gs_lr.fit(X_train, y_train)
    best_c = gs_lr.best_params_["classifier__C"]
    best_lr_score = gs_lr.best_score_
    best_lr_std = gs_lr.cv_results_["std_test_score"][gs_lr.best_index_]
    print(f"Logistic Regression: Best C = {best_c}, Mean CV F1 = {best_lr_score:.3f} (std: {best_lr_std:.3f})")

    # RF GridSearch: n_estimators in {50, 100, 150}, max_depth in {3, 4, 5, 6, 8}, max_features in {3, 4, 5}
    param_grid_rf = {
        "classifier__n_estimators": [50, 100, 150],
        "classifier__max_depth": [3, 4, 5, 6, 8],
        "classifier__max_features": [3, 4, 5]
    }
    pipe_rf_tune = Pipeline([
        ("preprocessor", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("classifier", RandomForestClassifier(random_state=42))
    ])
    gs_rf = GridSearchCV(pipe_rf_tune, param_grid_rf, cv=cv, scoring="f1", n_jobs=-1)
    gs_rf.fit(X_train, y_train)
    print(f"RF Combinations: {len(gs_rf.cv_results_['params'])}, Total fits: {len(gs_rf.cv_results_['params']) * 5}")
    best_rf_params = gs_rf.best_params_
    best_rf_score = gs_rf.best_score_
    best_rf_std = gs_rf.cv_results_["std_test_score"][gs_rf.best_index_]
    print(f"Random Forest: Best params = {best_rf_params}, Mean CV F1 = {best_rf_score:.3f} (std: {best_rf_std:.3f})")

    print("\n=== TASK 6: CHOOSE ALERT THRESHOLD BY COST & EVALUATE ON TEST ===")
    tuned_lr = gs_lr.best_estimator_
    tuned_rf = gs_rf.best_estimator_

    val_probs_lr = tuned_lr.predict_proba(X_val)[:, 1]
    val_probs_rf = tuned_rf.predict_proba(X_val)[:, 1]

    def cost_at_threshold(y_true, probs, thresh):
        preds = (probs >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        cost = 1200 * fn + 300 * fp
        return cost, tn, fp, fn, tp

    thresholds = np.round(np.arange(0.10, 0.95, 0.05), 2)
    
    # Cost curves on validation set
    best_thresh_rf, best_cost_rf = None, float("inf")
    print("RF Threshold Cost on Validation Set:")
    for th in thresholds:
        c, tn, fp, fn, tp = cost_at_threshold(y_val, val_probs_rf, th)
        if c < best_cost_rf:
            best_cost_rf = c
            best_thresh_rf = th
        print(f"  Thresh {th:.2f}: Cost = INR {c:,} (FN={fn}, FP={fp}, TP={tp})")
    print(f"--> Best RF Validation Threshold: {best_thresh_rf:.2f} at Cost INR {best_cost_rf:,}")

    best_thresh_lr, best_cost_lr = None, float("inf")
    print("\nLR Threshold Cost on Validation Set:")
    for th in thresholds:
        c, tn, fp, fn, tp = cost_at_threshold(y_val, val_probs_lr, th)
        if c < best_cost_lr:
            best_cost_lr = c
            best_thresh_lr = th
        print(f"  Thresh {th:.2f}: Cost = INR {c:,} (FN={fn}, FP={fp}, TP={tp})")
    print(f"--> Best LR Validation Threshold: {best_thresh_lr:.2f} at Cost INR {best_cost_lr:,}")

    # Evaluate on test set
    test_probs_rf = tuned_rf.predict_proba(X_test)[:, 1]
    test_probs_lr = tuned_lr.predict_proba(X_test)[:, 1]

    cost_test_rf, tn_rf, fp_rf, fn_rf, tp_rf = cost_at_threshold(y_test, test_probs_rf, best_thresh_rf)
    preds_test_rf = (test_probs_rf >= best_thresh_rf).astype(int)
    prec_test_rf = precision_score(y_test, preds_test_rf)
    rec_test_rf = recall_score(y_test, preds_test_rf)
    f1_test_rf = f1_score(y_test, preds_test_rf)

    cost_test_lr, tn_lr, fp_lr, fn_lr, tp_lr = cost_at_threshold(y_test, test_probs_lr, best_thresh_lr)
    preds_test_lr = (test_probs_lr >= best_thresh_lr).astype(int)
    prec_test_lr = precision_score(y_test, preds_test_lr)
    rec_test_lr = recall_score(y_test, preds_test_lr)
    f1_test_lr = f1_score(y_test, preds_test_lr)

    n_test_churners = y_test.sum()
    n_test_non_churners = len(y_test) - n_test_churners
    no_action_cost = 1200 * n_test_churners
    offer_everybody_cost = 300 * n_test_non_churners

    print("\n--- Test Set Evaluation ---")
    print(f"No-Action Cost: INR {no_action_cost:,}")
    print(f"Offer-Everybody Cost: INR {offer_everybody_cost:,}")
    print(f"Tuned Random Forest (Thresh {best_thresh_rf:.2f}): TN={tn_rf}, FP={fp_rf}, FN={fn_rf}, TP={tp_rf}")
    print(f"  Precision={prec_test_rf:.3f}, Recall={rec_test_rf:.3f}, F1={f1_test_rf:.3f}, Total Cost=INR {cost_test_rf:,} ({(cost_test_rf/no_action_cost)*100:.1f}% of no-action)")
    print(f"Tuned Logistic Regression (Thresh {best_thresh_lr:.2f}): TN={tn_lr}, FP={fp_lr}, FN={fn_lr}, TP={tp_lr}")
    print(f"  Precision={prec_test_lr:.3f}, Recall={rec_test_lr:.3f}, F1={f1_test_lr:.3f}, Total Cost=INR {cost_test_lr:,} ({(cost_test_lr/no_action_cost)*100:.1f}% of no-action)")

    print("\n=== TASK 7: EXPLAIN, PERSIST AND SCORE ===")
    # Selected model based on validation cost: Random Forest (lower validation cost)
    selected_pipeline = tuned_rf
    selected_thresh = best_thresh_rf
    selected_test_probs = test_probs_rf

    # Feature importances
    feature_names = selected_pipeline.named_steps["preprocessor"].get_feature_names_out()
    rf_importances = selected_pipeline.named_steps["classifier"].feature_importances_
    feat_imp_df = pd.DataFrame({"feature": feature_names, "importance": rf_importances}).sort_values("importance", ascending=False)
    print("Top 5 RF Features:")
    print(feat_imp_df.head(5).to_string(index=False))

    # Logistic regression coefficients
    lr_coefs = tuned_lr.named_steps["classifier"].coef_[0]
    lr_coef_df = pd.DataFrame({"feature": feature_names, "coefficient": lr_coefs})
    print("\nSample LR Feature Coefficients:")
    for f in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__recency_days"]:
        match = lr_coef_df[lr_coef_df["feature"] == f]
        if not match.empty:
            print(f"  {f}: {match['coefficient'].values[0]:+.3f}")

    # Save selected pipeline
    model_path = os.path.join("outputs", "churn_model.joblib")
    joblib.dump(selected_pipeline, model_path)
    print(f"\nSaved selected pipeline to {model_path}")

    # Reload and verify exact reproduction
    reloaded_pipeline = joblib.load(model_path)
    reloaded_preds = (reloaded_pipeline.predict_proba(X_test)[:, 1] >= selected_thresh).astype(int)
    assert np.array_equal(preds_test_rf, reloaded_preds), "Reloaded model predictions mismatch!"
    print("Reload verification SUCCESS: reloaded model reproduces predictions identically.")

    # Write outputs/test_scores.csv: 480 rows, subscriber_id, churn_probability, churned
    df_test_scores = pd.DataFrame({
        "subscriber_id": id_test.values,
        "churn_probability": np.round(selected_test_probs, 4),
        "churned": y_test.values
    })
    test_scores_path = os.path.join("outputs", "test_scores.csv")
    df_test_scores.to_csv(test_scores_path, index=False)
    print(f"Saved {test_scores_path} with {len(df_test_scores)} rows.")

if __name__ == "__main__":
    run_part_b()
