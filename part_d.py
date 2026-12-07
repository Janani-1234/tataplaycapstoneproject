"""
part_d.py - Support Copilot: Client resilience, Prompt design, Pydantic extraction with retry, and RAG Policy Assistant.
"""
import os
import re
import json
import pandas as pd
import numpy as np
from typing import Optional, Literal
from pydantic import BaseModel, Field, ValidationError

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.exceptions import OutputParserException

import chromadb
from chromadb.utils import embedding_functions

import mock_llm
from llm_client import call_llm, raw_post, BASE_DELAY

# =====================================================================
# TASK 1: API CLIENT VERIFICATION & DEMONSTRATIONS
# =====================================================================
def run_task_1_demos():
    print("=== TASK 1: CHAT API CLIENT VERIFICATION ===")
    
    # (a) No Auth header gives 401; wrong URL gives 404
    mock_llm.reset()
    resp_no_auth = raw_post(mock_llm.URL, headers={}, payload={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]})
    resp_wrong_url = raw_post("https://wrong-api-url.com", headers={"Authorization": "Bearer key"}, payload={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]})
    print(f"(a) No auth status: {resp_no_auth.status_code} (expected 401)")
    print(f"    Wrong URL status: {resp_wrong_url.status_code} (expected 404)")

    # (b) max_tokens=3 returns finish_reason="length"
    mock_llm.reset()
    resp_len = raw_post(mock_llm.URL, headers={"Authorization": "Bearer test"}, payload={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Tell me a long story about satellite television."}],
        "max_tokens": 3
    })
    print(f"(b) finish_reason with max_tokens=3: {resp_len.json()['choices'][0]['finish_reason']} (expected 'length')")

    # (c) Statelessness demonstration
    mock_llm.reset()
    ans_stateless = call_llm([{"role": "user", "content": "What is my name?"}])
    ans_stateful = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Hello Asha! How can I help you today?"},
        {"role": "user", "content": "What is my name?"}
    ])
    print(f"(c) Without history: '{ans_stateless}'")
    print(f"    With history: '{ans_stateful}'")

    # (d) 30 calls in a loop with retry recovery
    mock_llm.reset()
    recovered_429s = 0
    # Custom loop tracking recovered 429 calls
    for i in range(30):
        # We can observe mock_llm._state["calls"]
        before_calls = mock_llm._state["calls"]
        ans = call_llm([{"role": "user", "content": f"Ping {i}"}])
        after_calls = mock_llm._state["calls"]
        if (after_calls - before_calls) > 1:
            recovered_429s += (after_calls - before_calls - 1)
    total_calls = mock_llm._state["calls"]
    print(f"(d) 30 prompt calls made. Recovered 429 rate limits: {recovered_429s} (total mock_llm.post calls: {total_calls})")

# =====================================================================
# TASK 2: PROMPT DESIGN & FEW-SHOT TICKET CLASSIFICATION
# =====================================================================
def run_task_2_classification():
    print("\n=== TASK 2: PROMPT DESIGN & FEW-SHOT TICKET CLASSIFICATION ===")
    df_tickets = pd.read_csv("data/raw/tickets.csv")
    df_readable = df_tickets[df_tickets["text"] != "..."].copy()
    print(f"Total tickets: {len(df_tickets)}, Readable tickets: {len(df_readable)}")

    df_examples = pd.read_csv("data/raw/few_shot_examples.csv")
    examples_text = "\n".join([f"Ticket: {row['text']}\nLabel: {row['label']}" for _, row in df_examples.iterrows()])

    # Weak prompt
    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    
    # Strong zero-shot prompt
    strong_zero_sys = (
        "TICKET CLASSIFIER\n"
        "You are an expert customer support ticket classifier for Tata Play.\n"
        "Task: Read the customer support ticket and classify it into exactly one of the following four allowed labels:\n"
        "- billing\n"
        "- signal\n"
        "- plan_change\n"
        "- cancellation\n"
        "Constraint: Do not create any new labels. You must respond with only the label."
    )

    # Few-shot prompt
    few_shot_sys = (
        f"{strong_zero_sys}\n\n"
        f"Here are reference examples of correctly labeled tickets:\n\n"
        f"{examples_text}"
    )

    allowed_labels = {"billing", "signal", "plan_change", "cancellation"}

    def evaluate_prompt(sys_prompt, prompt_name):
        mock_llm.reset()
        prompt_tmpl = ChatPromptTemplate.from_messages([
            ("system", sys_prompt),
            ("human", "{ticket_text}")
        ])
        
        def invoke_chain(prompt_val):
            msgs = [{"role": ("system" if m.type=="system" else "user"), "content": m.content} for m in prompt_val.to_messages()]
            return call_llm(msgs)

        chain = prompt_tmpl | invoke_chain | StrOutputParser()

        predictions = []
        before_calls = mock_llm._state["calls"]
        for txt in df_readable["text"]:
            pred = chain.invoke({"ticket_text": txt}).strip()
            predictions.append(pred)
        after_calls = mock_llm._state["calls"]
        recovered = after_calls - len(df_readable) - before_calls

        valid_count = sum(p in allowed_labels for p in predictions)
        correct_count = sum(p == t for p, t in zip(predictions, df_readable["true_category"]))
        acc = (correct_count / len(df_readable)) * 100

        print(f"[{prompt_name}] Valid labels: {valid_count}/{len(df_readable)}, Correct: {correct_count}/{len(df_readable)} ({acc:.2f}%), Recovered 429s: {recovered}")
        return predictions

    weak_preds = evaluate_prompt(weak_sys, "Weak Prompt")
    zero_preds = evaluate_prompt(strong_zero_sys, "Strong Zero-Shot")
    few_preds = evaluate_prompt(few_shot_sys, "Few-Shot")

    # Output outputs/ticket_classification.csv
    df_out = pd.DataFrame({
        "ticket_id": df_readable["ticket_id"],
        "true_category": df_readable["true_category"],
        "zero_shot": zero_preds,
        "few_shot": few_preds
    })
    out_csv = os.path.join("outputs", "ticket_classification.csv")
    df_out.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")

    # Inspect the 4 tickets few-shot gets wrong
    wrong_mask = df_out["few_shot"] != df_out["true_category"]
    df_wrong = df_readable[wrong_mask.values].copy()
    df_wrong["predicted"] = [p for p, m in zip(few_preds, wrong_mask) if m]
    print("\nFour tickets few-shot got wrong:")
    for _, r in df_wrong.iterrows():
        print(f"  [{r['ticket_id']}] True: {r['true_category']}, Predicted: {r['predicted']}")
        print(f"    Text: {r['text']}")

# =====================================================================
# TASK 3: VALIDATED STRUCTURED EXTRACTION WITH RETRY
# =====================================================================
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool

def run_task_3_extraction():
    print("\n=== TASK 3: VALIDATED STRUCTURED EXTRACTION WITH RETRY ===")
    
    # 3 hand-crafted inputs demonstrating Pydantic validation
    print("Pydantic validation demonstrations:")
    # 1. string "3" converted to integer 3
    t1 = TicketRecord(category="billing", urgency="3", wants_refund=False)
    print(f"  1. Input urgency='3' -> parsed as integer {t1.urgency} (type: {type(t1.urgency).__name__})")

    # 2. urgency=9 raises ValidationError
    try:
        TicketRecord(category="billing", urgency=9, wants_refund=False)
    except ValidationError as e:
        err = e.errors()[0]
        print(f"  2. Input urgency=9 -> ValidationError on field '{err['loc'][0]}' (type: {err['type']})")

    # 3. category="refund" raises ValidationError
    try:
        TicketRecord(category="refund", urgency=3, wants_refund=False)
    except ValidationError as e:
        err = e.errors()[0]
        print(f"  3. Input category='refund' -> ValidationError on field '{err['loc'][0]}' (type: {err['type']})")

    # Chain setup with PydanticOutputParser
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt_tmpl = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR\nYou are an automated assistant that extracts structured information from support tickets.\n{format_instructions}"),
        ("human", "{ticket_text}")
    ]).partial(format_instructions=parser.get_format_instructions())

    df_all_tickets = pd.read_csv("data/raw/tickets.csv")
    print(f"\nProcessing all {len(df_all_tickets)} tickets with retry logic...")

    mock_llm.reset()
    start_calls = mock_llm._state["calls"]
    
    first_attempt_valid = 0
    valid_after_one_retry = 0
    manual_review_count = 0
    first_attempt_failures = []
    
    extraction_results = []

    for idx, row in df_all_tickets.iterrows():
        tid = row["ticket_id"]
        txt = row["text"]

        formatted_messages = prompt_tmpl.format_messages(ticket_text=txt)
        msgs = [{"role": ("system" if m.type=="system" else "user"), "content": m.content} for m in formatted_messages]

        status = "manual_review"
        attempts = 0
        record_obj = None

        for attempt in range(1, 4): # max 3 attempts total (initial + 2 retries)
            attempts = attempt
            try:
                raw_reply = call_llm(msgs)
            except Exception as e:
                raw_reply = str(e)

            # Try parsing
            try:
                parsed = parser.parse(raw_reply)
                record_obj = parsed
                status = "valid"
                if attempt == 1:
                    first_attempt_valid += 1
                elif attempt == 2:
                    valid_after_one_retry += 1
                break
            except (OutputParserException, ValidationError, Exception) as err:
                if attempt == 1:
                    first_attempt_failures.append({
                        "ticket_id": tid,
                        "reply": raw_reply,
                        "error": str(err)
                    })
                # Append assistant reply and validation error user message for retry
                msgs.append({"role": "assistant", "content": raw_reply})
                msgs.append({"role": "user", "content": f"VALIDATION ERROR: {str(err)}"})

        if status == "manual_review":
            manual_review_count += 1
            rec_json = None
        else:
            rec_json = record_obj.model_dump()

        extraction_results.append({
            "ticket_id": tid,
            "status": status,
            "attempts": attempts,
            "record": rec_json
        })

    end_calls = mock_llm._state["calls"]
    recovered_429s = end_calls - sum(r["attempts"] for r in extraction_results) - start_calls

    print(f"Extraction Summary:")
    print(f"  Valid on 1st attempt: {first_attempt_valid}")
    print(f"  Valid after 1 retry: {valid_after_one_retry}")
    print(f"  Manual review: {manual_review_count}")
    print(f"  First-attempt failures total: {len(first_attempt_failures)}")
    print(f"  Recovered 429 rate limits: {recovered_429s}")

    # Inspect first-attempt failures breakdown
    invalid_json_count = 0
    schema_violation_count = 0
    urgency_7_count = 0
    cat_outside_count = 0

    for f in first_attempt_failures:
        rep = f["reply"]
        try:
            parsed_j = json.loads(rep)
            schema_violation_count += 1
            if parsed_j.get("urgency") == 7:
                urgency_7_count += 1
            if parsed_j.get("category") == "Billing Issue":
                cat_outside_count += 1
        except:
            invalid_json_count += 1

    print(f"  First-attempt failures breakdown:")
    print(f"    Invalid JSON: {invalid_json_count} (wrapped prose / unreadable)")
    print(f"    Schema violations: {schema_violation_count} (urgency=7: {urgency_7_count}, category outside list: {cat_outside_count})")

    # Inspect valid records stats
    valid_records = [r["record"] for r in extraction_results if r["record"] is not None]
    wants_ref_count = sum(1 for r in valid_records if r.get("wants_refund") is True)
    null_sub_count = sum(1 for r in valid_records if r.get("subscriber_id") is None)
    print(f"  Among {len(valid_records)} valid records: {wants_ref_count} want refund, {null_sub_count} have null subscriber_id")

    # Write outputs/ticket_extractions.jsonl
    jsonl_path = os.path.join("outputs", "ticket_extractions.jsonl")
    with open(jsonl_path, "w") as f:
        for item in extraction_results:
            f.write(json.dumps(item) + "\n")
    print(f"Saved {jsonl_path}")

# =====================================================================
# TASK 4: RETRIEVAL-AUGMENTED POLICY ASSISTANT
# =====================================================================
def chunk_text(text, size=400, overlap=60):
    """
    Chunks text starting at 0, 340, 680... while start + overlap < len(text).
    """
    step = size - overlap
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start+size])
        start += step
    return chunks

def run_task_4_rag():
    print("\n=== TASK 4: RETRIEVAL-AUGMENTED POLICY ASSISTANT ===")
    policy_dir = os.path.join("data", "policies")
    policy_files = sorted(os.listdir(policy_dir))
    
    # 4(a) Chunking
    all_chunks = []
    all_metadatas = []
    all_ids = []
    
    print("4(a) Policy Chunks (size=400, overlap=60):")
    for fname in policy_files:
        fpath = os.path.join(policy_dir, fname)
        with open(fpath, "r", encoding="utf-8") as f:
            txt = f.read().strip()
        f_chunks = chunk_text(txt, size=400, overlap=60)
        print(f"  {fname}: {len(f_chunks)} chunks")
        for i, chk in enumerate(f_chunks):
            cid = f"{fname}_chunk_{i}"
            all_chunks.append(chk)
            all_metadatas.append({"source": fname, "chunk": i})
            all_ids.append(cid)
    print(f"Total chunks: {len(all_chunks)}")

    # 4(b) Embed and store with ChromaDB
    chroma_client = chromadb.Client()
    emb_fn = embedding_functions.ONNXMiniLM_L6_V2()
    
    try:
        chroma_client.delete_collection("policies_400")
    except:
        pass
    collection = chroma_client.create_collection(
        name="policies_400",
        metadata={"hnsw:space": "cosine"},
        embedding_function=emb_fn
    )
    collection.add(
        ids=all_ids,
        documents=all_chunks,
        metadatas=all_metadatas
    )

    def retrieve(query, k=3):
        results = collection.query(query_texts=[query], n_results=k)
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results["distances"][0]
        retrieved = []
        for d, m, dist in zip(docs, metas, distances):
            sim = 1.0 - dist
            retrieved.append({"source": m["source"], "similarity": sim, "text": d})
        return retrieved

    # 4(c) Evaluate retrieval on policy_eval.csv
    df_eval = pd.read_csv("data/raw/policy_eval.csv")
    print(f"\n4(c) Evaluating on {len(df_eval)} questions...")

    # Load policy texts for keyword baseline
    policy_texts = {}
    for fn in policy_files:
        with open(os.path.join(policy_dir, fn), "r", encoding="utf-8") as f:
            policy_texts[fn] = f.read().lower()

    def keyword_baseline(question):
        q_words = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
        best_f, best_cnt = None, -1
        for fn in sorted(policy_texts.keys()):
            cnt = sum(w in policy_texts[fn] for w in q_words)
            if cnt > best_cnt:
                best_cnt = cnt
                best_f = fn
        return best_f

    top3_hits = 0
    top1_hits = 0
    ans_sims = []
    unans_sims = []
    kw_hits = 0

    eval_records = []

    for idx, row in df_eval.iterrows():
        q = row["question"]
        exp_f = str(row["expected_file"]).strip() if pd.notna(row["expected_file"]) else ""
        exp_fact = str(row["expected_fact"]).strip() if pd.notna(row["expected_fact"]) else ""

        hits = retrieve(q, k=3)
        top1 = hits[0]
        top1_f = top1["source"]
        top1_sim = top1["similarity"]
        hit_at_3 = any(h["source"] == exp_f for h in hits)

        if exp_f != "":
            if hit_at_3: top3_hits += 1
            if top1_f == exp_f: top1_hits += 1
            ans_sims.append(top1_sim)
            kw_match = keyword_baseline(q)
            if kw_match == exp_f: kw_hits += 1
        else:
            unans_sims.append(top1_sim)

        # 4(d) Calibrate and ground
        threshold = 0.32
        if top1_sim < threshold:
            grounded_ans = "I don't have enough information to answer that."
        else:
            # Build grounded prompt
            ctx_formatted = "\n\n".join([f"[{h['source']}]\n{h['text']}" for h in hits])
            user_msg = f"CONTEXT:\n{ctx_formatted}\n\nQUESTION:\n{q}"
            sys_msg = "POLICY ASSISTANT. Answer the question using only the context below and say you do not have enough information otherwise."
            grounded_ans = call_llm([{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}])

        # Ungrounded prompt
        ungrounded_ans = call_llm([
            {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
            {"role": "user", "content": q}
        ])

        eval_records.append({
            "question": q,
            "expected_file": exp_f,
            "top1_source": top1_f,
            "top1_similarity": round(top1_sim, 4),
            "hit_at_3": hit_at_3 if exp_f != "" else False,
            "grounded_answer": grounded_ans,
            "ungrounded_answer": ungrounded_ans,
            "expected_fact": exp_fact
        })

    print(f"Answerable Questions (12): Top-3 file hits = {top3_hits}/12, Top-1 file hits = {top1_hits}/12")
    print(f"Top-1 similarity range for 12 answerable: {min(ans_sims):.3f} to {max(ans_sims):.3f} (mean: {np.mean(ans_sims):.3f})")
    print(f"Top-1 similarity for 4 unanswerable: {[round(s, 3) for s in unans_sims]}")
    print(f"Keyword baseline top-1 correct: {kw_hits}/12")

    # Check grounded answers against expected facts
    fact_contain_count = 0
    fallback_count = 0
    for r in eval_records:
        if r["expected_file"] != "":
            if r["expected_fact"] in r["grounded_answer"]:
                fact_contain_count += 1
        else:
            if r["grounded_answer"] == "I don't have enough information to answer that.":
                fallback_count += 1
    print(f"Grounded answers containing expected fact: {fact_contain_count}/12")
    print(f"Unanswerable questions receiving fallback sentence: {fallback_count}/4")

    # Write outputs/rag_eval.csv
    df_rag_out = pd.DataFrame(eval_records)[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer", "ungrounded_answer"]]
    rag_csv_path = os.path.join("outputs", "rag_eval.csv")
    df_rag_out.to_csv(rag_csv_path, index=False)
    print(f"Saved {rag_csv_path}")

    # 4(e) Chunk size experiment (size=200, overlap=30)
    print("\n4(e) Chunk Size Experiment (size=200, overlap=30):")
    chunks_200 = []
    metas_200 = []
    ids_200 = []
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
    for idx, row in df_eval[df_eval["expected_file"] != ""].iterrows():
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

    print(f"With size=200: Expected fact in top-3 chunks for {facts_in_top3_200}/12 questions")
    print(f"With size=200: Grounded answers containing expected fact for {grounded_contains_fact_200}/12 questions")

if __name__ == "__main__":
    run_task_1_demos()
    run_task_2_classification()
    run_task_3_extraction()
    run_task_4_rag()
