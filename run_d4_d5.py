"""Run only Part D Task 4 chunk-size experiment (4e) and Part D Task 5 (Copilot).
Task 4(a-d) already ran and produced outputs/rag_eval.csv; the ONNX model is now cached."""
import mock_llm
import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
import os
from llm_client import call_llm
from part_d import chunk_text

def run_chunk_experiment_only():
    policy_dir = os.path.join("data", "policies")
    policy_files = sorted(os.listdir(policy_dir))
    df_eval = pd.read_csv("data/raw/policy_eval.csv")

    emb_fn = embedding_functions.ONNXMiniLM_L6_V2()
    chroma_client = chromadb.Client()

    print("\n4(e) Chunk Size Experiment (size=200, overlap=30):")
    chunks_200, metas_200, ids_200 = [], [], []
    for fname in policy_files:
        fpath = os.path.join(policy_dir, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        f_chks = chunk_text(txt, size=200, overlap=30)
        for i, chk in enumerate(f_chks):
            chunks_200.append(chk)
            metas_200.append({"source": fname, "chunk": i})
            ids_200.append(f"{fname}_200_{i}")
    print(f"Total chunks (200/30): {len(chunks_200)}")

    try:
        chroma_client.delete_collection("policies_200")
    except:
        pass
    col_200 = chroma_client.create_collection(
        name="policies_200",
        metadata={"hnsw:space": "cosine"},
        embedding_function=emb_fn
    )
    col_200.add(ids=ids_200, documents=chunks_200, metadatas=metas_200)

    facts_in_top3_200 = 0
    grounded_contains_fact_200 = 0
    answerable = df_eval[df_eval["expected_file"].notna() & (df_eval["expected_file"] != "")]

    for idx, row in answerable.iterrows():
        q = row["question"]
        exp_fact = str(row["expected_fact"]) if pd.notna(row["expected_fact"]) else ""
        res = col_200.query(query_texts=[q], n_results=3)
        top3_text = " ".join(res["documents"][0])
        if exp_fact and exp_fact in top3_text:
            facts_in_top3_200 += 1

        ctx_200 = "\n\n".join([f"[{m['source']}]\n{t}" for m, t in zip(res["metadatas"][0], res["documents"][0])])
        user_msg = f"CONTEXT:\n{ctx_200}\n\nQUESTION:\n{q}"
        sys_msg = "POLICY ASSISTANT. Answer the question using only the context below and say you do not have enough information otherwise."
        ans = call_llm([{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}])
        if exp_fact and exp_fact in ans:
            grounded_contains_fact_200 += 1

    print(f"With size=200: Expected fact in top-3 chunks for {facts_in_top3_200}/{len(answerable)} questions")
    print(f"With size=200: Grounded answers containing expected fact for {grounded_contains_fact_200}/{len(answerable)} questions")

mock_llm.reset()
run_chunk_experiment_only()

mock_llm.reset()
from copilot import run_copilot
run_copilot()
