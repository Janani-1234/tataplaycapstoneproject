"""
copilot.py - Retention Copilot brief generator combining SQL DB, Churn Model, K-Means Segments, and RAG Policy Retrieval.
"""
import os
import re
import json
import sqlite3
import joblib
import pandas as pd
import numpy as np
from typing import Literal
from pydantic import BaseModel, ValidationError

import chromadb
from chromadb.utils import embedding_functions

from features import ALL_FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES, build_modelling_dataframe
from llm_client import call_llm
from part_d import chunk_text

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str

def init_policy_vectorstore():
    """Initializes in-memory ChromaDB collection with the 13 chunks of policies."""
    policy_dir = os.path.join("data", "policies")
    policy_files = sorted(os.listdir(policy_dir))
    
    chunks = []
    metas = []
    ids = []
    for fname in policy_files:
        fpath = os.path.join(policy_dir, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        f_chunks = chunk_text(txt, size=400, overlap=60)
        for i, chk in enumerate(f_chunks):
            chunks.append(chk)
            metas.append({"source": fname, "chunk": i})
            ids.append(f"{fname}_{i}")

    client = chromadb.Client()
    emb_fn = embedding_functions.ONNXMiniLM_L6_V2()
    try:
        client.delete_collection("copilot_policies")
    except:
        pass
    collection = client.create_collection(
        name="copilot_policies",
        metadata={"hnsw:space": "cosine"},
        embedding_function=emb_fn
    )
    collection.add(ids=ids, documents=chunks, metadatas=metas)
    return collection

def build_brief(subscriber_id, db_conn, model, df_segments, df_priority, collection):
    """
    Builds and validates a retention brief for a single subscriber.
    """
    # 1. Read subscriber and recharges from SQLite DB
    df_s = pd.read_sql_query(f"SELECT * FROM subscribers WHERE subscriber_id = '{subscriber_id}'", db_conn)
    df_r = pd.read_sql_query(f"SELECT * FROM recharges WHERE subscriber_id = '{subscriber_id}'", db_conn)
    
    # Missing values from SQLite arrive as None; replace with np.nan
    df_s = df_s.replace({None: np.nan})
    df_r = df_r.replace({None: np.nan})

    # Build full modelling row
    full_row = build_modelling_dataframe(df_s, df_r)
    full_row = full_row.replace({None: np.nan})
    
    # 2. Re-score churn probability with loaded model
    X_sub = full_row[ALL_FEATURES]
    model_prob = float(model.predict_proba(X_sub)[:, 1][0])
    
    # Read priority file prob and assert match to 4 decimal places
    p_match = df_priority[df_priority["subscriber_id"] == subscriber_id]
    if not p_match.empty:
        file_prob = float(p_match["churn_probability"].values[0])
        assert abs(model_prob - file_prob) < 1e-4, f"Mismatch in churn probability for {subscriber_id}: {model_prob:.4f} vs {file_prob:.4f}"

    # Derive risk band: High (>= 0.40), Medium (>= 0.20), Low (< 0.20)
    if model_prob >= 0.40:
        risk_band = "High"
    elif model_prob >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    tenure_months = int(full_row["tenure_months"].values[0])
    failed_recharges_6m = int(full_row["n_failed_6m"].values[0])

    # 3. Read segment name
    seg_match = df_segments[df_segments["subscriber_id"] == subscriber_id]
    segment_name = seg_match["segment_name"].values[0] if not seg_match.empty else "Standard"

    # 4. Retrieve top 3 policy chunks
    query = f"retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {failed_recharges_6m} failed recharges"
    q_res = collection.query(query_texts=[query], n_results=3)
    docs = q_res["documents"][0]
    metas = q_res["metadatas"][0]

    ctx_blocks = "\n\n".join([f"[{m['source']}]\n{d}" for m, d in zip(metas, docs)])

    # 5. Build prompt
    sys_msg = (
        "RETENTION BRIEF\n"
        "You are an AI retention copilot for Tata Play.\n"
        "Reply with one valid JSON object only, using only the provided policy context.\n"
        "JSON Schema: {\"subscriber_id\": str, \"risk_band\": str, \"recommended_action\": str, \"policy_source\": str}"
    )

    user_msg = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {failed_recharges_6m}\n"
        f"segment: {segment_name}\n\n"
        f"POLICY CONTEXT:\n{ctx_blocks}"
    )

    # 6. Call model and validate with Pydantic with parse-and-retry
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    validated_brief = None

    for attempt in range(1, 4):
        raw_reply = call_llm(msgs)
        try:
            # Extract JSON from reply
            j_match = re.search(r"\{.*\}", raw_reply, re.DOTALL)
            if not j_match:
                raise ValueError("Response does not contain valid JSON object.")
            data = json.loads(j_match.group(0))
            brief_obj = RetentionBrief(**data)

            # Consistency checks
            assert brief_obj.subscriber_id == subscriber_id, f"Subscriber ID mismatch: {brief_obj.subscriber_id} vs {subscriber_id}"
            assert brief_obj.risk_band == risk_band, f"Risk band mismatch: {brief_obj.risk_band} vs {risk_band}"
            assert brief_obj.policy_source in ["retention_offers_policy.txt", "none", "unknown"], f"Unexpected policy source: {brief_obj.policy_source}"

            validated_brief = brief_obj
            break
        except (ValidationError, AssertionError, Exception) as err:
            msgs.append({"role": "assistant", "content": raw_reply})
            msgs.append({"role": "user", "content": f"VALIDATION ERROR: {str(err)}"})

    if validated_brief is None:
        raise RuntimeError(f"Failed to generate valid brief for {subscriber_id} after retries.")

    result_payload = {
        "subscriber_id": subscriber_id,
        "facts": {
            "risk_band": risk_band,
            "churn_probability": round(model_prob, 4),
            "tenure_months": tenure_months,
            "failed_recharges_6m": failed_recharges_6m,
            "segment": segment_name
        },
        "brief": validated_brief.model_dump()
    }
    return result_payload

def run_copilot():
    print("=== TASK 5: RETENTION COPILOT ===")
    db_path = os.path.join("data", "tataplay.db")
    conn = sqlite3.connect(db_path)
    
    model = joblib.load("outputs/churn_model.joblib")
    df_segments = pd.read_csv("outputs/segments.csv")
    df_priority = pd.read_csv("outputs/retention_priority.csv")
    collection = init_policy_vectorstore()

    priority_subs = df_priority["subscriber_id"].tolist()
    print(f"Generating briefs for {len(priority_subs)} high-priority subscribers...")

    briefs_output = []
    for sid in priority_subs:
        b = build_brief(sid, conn, model, df_segments, df_priority, collection)
        briefs_output.append(b)

    conn.close()

    # Write outputs/retention_briefs.jsonl
    out_path = os.path.join("outputs", "retention_briefs.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for b in briefs_output:
            f.write(json.dumps(b) + "\n")
    print(f"Saved {out_path} with {len(briefs_output)} briefs.")

    # Summary statistics
    risk_bands = [b["brief"]["risk_band"] for b in briefs_output]
    actions = [b["brief"]["recommended_action"] for b in briefs_output]
    sources = [b["brief"]["policy_source"] for b in briefs_output]

    print("\nRetention Briefs Summary:")
    print(f"  All {len(briefs_output)} briefs valid and consistent: True")
    print("  Risk Band Breakdown:")
    for rb, cnt in pd.Series(risk_bands).value_counts().items():
        print(f"    {rb}: {cnt}")
    print("  Recommended Action Breakdown:")
    for act, cnt in pd.Series(actions).value_counts().items():
        print(f"    {act}: {cnt}")
    print("  Policy Source Breakdown:")
    for src, cnt in pd.Series(sources).value_counts().items():
        print(f"    {src}: {cnt}")

if __name__ == "__main__":
    run_copilot()
