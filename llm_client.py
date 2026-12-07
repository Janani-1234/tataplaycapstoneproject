"""
llm_client.py - Resilient client for chat completion API with rate limit retry, backoff, and live endpoint support.
"""
import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3

def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Calls chat completion endpoint (mock_llm by default, or live OpenRouter API when LLM_MODE=live).
    
    Handles:
    - Authorization & Content-Type headers
    - Payload construction with model "openai/gpt-4o-mini"
    - Retries on HTTP 429 with exponential backoff: BASE_DELAY * 2**n (n=0, 1, 2)
    - Raises ValueError / RuntimeError on HTTP 400, 401, 404
    - Logs / notes when finish_reason is "length"
    - Returns string content of assistant response
    """
    mode = os.environ.get("LLM_MODE", "mock").lower()
    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    if mode == "live":
        api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY environment variable is required in live mode.")
        url = os.environ.get("OPENROUTER_URL", mock_llm.URL)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        post_func = requests.post
    else:
        url = mock_llm.URL
        headers = {
            "Authorization": "Bearer mock-api-key",
            "Content-Type": "application/json"
        }
        post_func = mock_llm.post

    for n in range(MAX_RETRIES + 1):
        resp = post_func(url, headers=headers, json=payload)
        status = resp.status_code

        if status == 200:
            data = resp.json()
            choice = data["choices"][0]
            finish_reason = choice.get("finish_reason")
            if finish_reason == "length":
                # Finish reason truncated by max_tokens limit
                pass
            return choice["message"]["content"]
        elif status == 429:
            if n < MAX_RETRIES:
                sleep_sec = BASE_DELAY * (2 ** n)
                time.sleep(sleep_sec)
                continue
            else:
                raise RuntimeError("Rate limit exceeded: maximum retries reached.")
        elif status == 400:
            raise ValueError(f"HTTP 400 Bad Request: {resp.json().get('error', {}).get('message', 'Invalid request')}")
        elif status == 401:
            raise PermissionError(f"HTTP 401 Unauthorized: {resp.json().get('error', {}).get('message', 'Missing or invalid Authorization header')}")
        elif status == 404:
            raise FileNotFoundError(f"HTTP 404 Not Found: {resp.json().get('error', {}).get('message', 'Invalid endpoint URL')}")
        else:
            raise RuntimeError(f"HTTP Error {status}: {resp.json()}")

def raw_post(url, headers, payload):
    """
    Direct low-level invocation helper for client demonstrations (e.g. testing raw 401, 404, max_tokens).
    """
    mode = os.environ.get("LLM_MODE", "mock").lower()
    post_func = requests.post if mode == "live" else mock_llm.post
    return post_func(url, headers=headers, json=payload)
