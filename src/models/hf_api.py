import os
import time

import requests
from dotenv import load_dotenv

from src.common.config import MODEL

load_dotenv()

API_URL = f"{MODEL['api_host'].rstrip('/')}/models/{MODEL['hf_model']}"


def classify_khmer(
    text, token=None, timeout=None, max_retries=None, use_local_fallback=None
):
    token = token or os.getenv("HUGGINGFACE_API_KEY", "")
    timeout = timeout if timeout is not None else int(MODEL["timeout_seconds"])
    max_retries = max_retries if max_retries is not None else int(MODEL["max_retries"])
    if use_local_fallback is None:
        use_local_fallback = bool(MODEL.get("use_local_fallback", True))
    try:
        return _call_api(text, token, timeout, max_retries)
    except Exception:
        if use_local_fallback:
            return _call_local(text)
        raise


def _call_api(text, token, timeout, max_retries):
    headers = {"Authorization": f"Bearer {token}"}
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(
                API_URL, headers=headers, json={"inputs": text}, timeout=timeout
            )
            if resp.status_code == 503:
                raise RuntimeError("model is loading on HF, retrying")
            resp.raise_for_status()
            return _parse(resp.json())
        except Exception as e:
            last_error = e
            if attempt < max_retries:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"HF API failed after {max_retries + 1} attempts: {last_error}")


def _call_local(text):
    from src.models.local_model import predict_fallback

    return predict_fallback(text)


def _parse(payload):
    if isinstance(payload, list) and payload:
        top = payload[0]
        return top.get("label", ""), float(top.get("score", 0.0))
    raise ValueError(f"unexpected HF response: {payload}")
